import json
import torch
import numpy as np
import pandas as pd
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DefaultDataCollator
)
from dataset import (
    TokenizationConfig,
    load_extractive_qa_dataset,
    tokenize_training_dataset,
    tokenize_validation_dataset
)
from datasets import Dataset

DATA_PATH = '../data/extractive_qa.csv'
OUTPUT_DIR = "analysis_experiments"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_CHECKPOINT = "distilbert-base-cased-distilled-squad"

def normalize_text(s):
    """Lower text, remove punctuation, articles and extra whitespace."""
    import re
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^\w\s]", "", s)
    return " ".join(s.split())

def compute_metrics_single(gold_text, pred_text):
    """Computes EM and F1 for a single pair."""
    gold_toks = normalize_text(gold_text).split()
    pred_toks = normalize_text(pred_text).split()

    em = 1 if normalize_text(gold_text) == normalize_text(pred_text) else 0

    if len(gold_toks) == 0 or len(pred_toks) == 0:
        f1 = int(gold_toks == pred_toks)
    else:
        common = set(gold_toks) & set(pred_toks)
        if len(common) == 0:
            f1 = 0
        else:
            prec = len(common) / len(pred_toks)
            rec = len(common) / len(gold_toks)
            f1 = 2 * (prec * rec) / (prec + rec)
    return em, f1

def get_predictions(model, tokenizer, dataset_raw, config, batch_size=16):
    tokenized_val = tokenize_validation_dataset(dataset_raw, tokenizer, config)
    model.to(DEVICE)
    model.eval()

    best_predictions = {} # {example_id: (text, score)}

    for i in range(0, len(tokenized_val), batch_size):
        batch = tokenized_val[i : i + batch_size]
        input_ids = torch.tensor(batch["input_ids"]).to(DEVICE)
        attention_mask = torch.tensor(batch["attention_mask"]).to(DEVICE)

        with torch.no_grad():
            outputs = model(input_ids, attention_mask)

        start_logits = outputs.start_logits.cpu().numpy()
        end_logits = outputs.end_logits.cpu().numpy()

        current_batch_size = len(batch["input_ids"])
        for j in range(current_batch_size):
            example_id = batch["example_id"][j]
            start_idx = start_logits[j].argmax()
            end_idx = end_logits[j].argmax()

            score = start_logits[j][start_idx] + end_logits[j][end_idx]

            # Extract text
            current_input_ids = batch["input_ids"][j]
            pred_tokens = current_input_ids[start_idx : end_idx + 1]
            pred_text = tokenizer.decode(pred_tokens, skip_special_tokens=True)

            if example_id not in best_predictions or score > best_predictions[example_id][1]:
                best_predictions[example_id] = (pred_text, score)

    return {k: v[0] for k, v in best_predictions.items()}

def evaluate_stratified(model, tokenizer, dataset_raw, config):
    predictions = get_predictions(model, tokenizer, dataset_raw, config)
    buckets = {k: {"em": [], "f1": [], "count": 0} for k in ["who", "what", "where", "when", "why", "how", "other"]}

    total_em = []
    total_f1 = []

    for row in dataset_raw:
        ex_id = str(row["id"])
        gold_text = row["answer_text"]
        question = row["question"].strip().lower()
        pred_text = predictions.get(ex_id, "")

        em, f1 = compute_metrics_single(gold_text, pred_text)
        total_em.append(em)
        total_f1.append(f1)

        q_type = "other"
        first_word = question.split()[0]
        if first_word in buckets:
            q_type = first_word

        buckets[q_type]["em"].append(em)
        buckets[q_type]["f1"].append(f1)
        buckets[q_type]["count"] += 1

    overall_em = sum(total_em) / len(total_em) * 100
    overall_f1 = sum(total_f1) / len(total_f1) * 100

    return buckets, overall_em, overall_f1

def run_analysis_pipeline(raw_datasets):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
    config = TokenizationConfig()

    print("\n>>> Evaluating Zero-Shot Baseline (Pre-trained SQuAD)...")
    model_zs = AutoModelForQuestionAnswering.from_pretrained(MODEL_CHECKPOINT)
    zs_buckets, zs_em, zs_f1 = evaluate_stratified(model_zs, tokenizer, raw_datasets["validation"], config)
    print(f"Zero-Shot Overall: EM={zs_em:.2f}, F1={zs_f1:.2f}")
    del model_zs
    torch.cuda.empty_cache()

    fractions = [0.1, 0.25, 0.5, 1.0]
    efficiency_results = {0.0: {"em": zs_em, "f1": zs_f1}}

    full_train = raw_datasets["train"]
    best_model = None

    for frac in fractions:
        print(f"\n\n>>> Training on {frac*100}% of data... <<<")

        if frac < 1.0:
            subset_size = int(len(full_train) * frac)
            train_subset = full_train.shuffle(seed=42).select(range(subset_size))
        else:
            train_subset = full_train

        print(f"Training examples: {len(train_subset)}")

        tokenized_train = tokenize_training_dataset(train_subset, tokenizer, config)
        tokenized_val = tokenize_validation_dataset(raw_datasets["validation"], tokenizer, config)

        model = AutoModelForQuestionAnswering.from_pretrained(MODEL_CHECKPOINT)

        args = TrainingArguments(
            output_dir=f"{OUTPUT_DIR}/frac_{frac}",
            learning_rate=2e-5,
            per_device_train_batch_size=16,
            num_train_epochs=5,
            weight_decay=0.01,
            logging_steps=10,
            use_cpu=not torch.cuda.is_available()
        )

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=tokenized_train,
            tokenizer=tokenizer,
            data_collator=DefaultDataCollator(),
        )

        trainer.train()

        _, em, f1 = evaluate_stratified(model, tokenizer, raw_datasets["validation"], config)

        efficiency_results[frac] = {"em": em, "f1": f1}
        print(f"Result for {frac*100}%: EM={em:.2f}, F1={f1:.2f}")

        if frac == 1.0:
            best_model = model

    print("\n>>> Evaluating Best Fine-Tuned Model...")
    ft_buckets, ft_em, ft_f1 = evaluate_stratified(best_model, tokenizer, raw_datasets["validation"], config)

    return efficiency_results, zs_buckets, ft_buckets

def print_stratified_comparison(zs_buckets, ft_buckets):
    print("\n" + "="*70)
    print(f"{'QUESTION TYPE':<15} | {'COUNT':<5} | {'ZERO-SHOT F1':<15} | {'FINE-TUNED F1':<15} | {'GAIN (+/-)':<10}")
    print("-" * 70)

    for q_type in ["who", "what", "where", "when", "why", "how", "other"]:
        zs_data = zs_buckets[q_type]
        ft_data = ft_buckets[q_type]
        count = zs_data["count"]

        if count > 0:
            zs_f1 = sum(zs_data["f1"]) / count * 100
            ft_f1 = sum(ft_data["f1"]) / count * 100
            gain = ft_f1 - zs_f1

            print(f"{q_type:<15} | {count:<5} | {zs_f1:<15.2f} | {ft_f1:<15.2f} | {gain:+.2f}")
    print("="*70)

if __name__ == "__main__":
    raw_datasets = load_extractive_qa_dataset(DATA_PATH)

    eff_res, zs_buckets, ft_buckets = run_analysis_pipeline(raw_datasets)

    print("\n\n" + "="*40)
    print("FINAL DATA EFFICIENCY REPORT")
    print("="*40)
    print(f"{'Fraction':<10} | {'EM':<8} | {'F1':<8}")
    print("-" * 46)
    for frac in [0.0, 0.1, 0.25, 0.5, 1.0]:
        res = eff_res[frac]
        print(f"{frac*100:<9}% | {res['em']:.2f}   | {res['f1']:.2f}")

    print_stratified_comparison(zs_buckets, ft_buckets)