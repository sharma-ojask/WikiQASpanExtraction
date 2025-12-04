import json
import torch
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
OUTPUT_DIR = "baseline_experiments"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def compute_metrics(gold_text, pred_text):
    def normalize_text(s):
        import re
        s = s.lower()
        s = re.sub(r"\b(a|an|the)\b", " ", s)
        s = re.sub(r"[^\w\s]", "", s)
        return " ".join(s.split())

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

def evaluate_model(model, tokenizer, dataset_raw, config, batch_size=16):
    print("   -> Tokenizing validation set...")
    tokenized_val = tokenize_validation_dataset(dataset_raw, tokenizer, config)

    id_to_gold = {str(row["id"]): row["answer_text"] for row in dataset_raw}

    model.to(DEVICE)
    model.eval()

    best_predictions = {}

    print("   -> Running inference...")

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
            example_id = batch["example_id"][j] # Access the list at index j
            start_idx = start_logits[j].argmax()
            end_idx = end_logits[j].argmax()

            current_input_ids = batch["input_ids"][j]
            pred_tokens = current_input_ids[start_idx : end_idx + 1]
            pred_text = tokenizer.decode(pred_tokens, skip_special_tokens=True)

            score = start_logits[j][start_idx] + end_logits[j][end_idx]

            if example_id not in best_predictions or score > best_predictions[example_id][1]:
                best_predictions[example_id] = (pred_text, score)

    em_scores = []
    f1_scores = []

    for ex_id, gold_text in id_to_gold.items():
        pred_text = best_predictions.get(ex_id, ("", 0.0))[0]

        em, f1 = compute_metrics(gold_text, pred_text)
        em_scores.append(em)
        f1_scores.append(f1)

    avg_em = sum(em_scores) / len(em_scores)
    avg_f1 = sum(f1_scores) / len(f1_scores)

    return avg_em * 100, avg_f1 * 100

def run_experiment_1_zeroshot(datasets_dict):
    print("\n=== Experiment 1: Zero-Shot Baseline (DistilBERT-SQuAD) ===")
    model_name = "distilbert-base-cased-distilled-squad"
    print(f"Loading {model_name}...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)

    em, f1 = evaluate_model(model, tokenizer, datasets_dict["validation"], TokenizationConfig())
    print(f"RESULTS [Zero-Shot]: EM = {em:.2f} | F1 = {f1:.2f}")
    return em, f1

def run_experiment_2_finetune_distilbert(datasets_dict):
    print("\n=== Experiment 2: Comparative Baseline (Fine-tune distilbert-base-cased) ===")
    model_name = "distilbert-base-cased"
    print(f"Loading {model_name}...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)
    config = TokenizationConfig()

    print("Tokenizing training data...")
    tokenized_train = tokenize_training_dataset(datasets_dict["train"], tokenizer, config)
    tokenized_val = tokenize_validation_dataset(datasets_dict["validation"], tokenizer, config)

    args = TrainingArguments(
        output_dir=f"{OUTPUT_DIR}/distilbert_base_cased",
        learning_rate=1e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        eval_strategy="epoch",
        num_train_epochs=20,
        weight_decay=0.01,
        save_total_limit=1,
        logging_steps=1,
        use_cpu=not torch.cuda.is_available()
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=DefaultDataCollator(),
    )

    print("Starting training...")
    trainer.train()

    print("Saving model...")
    trainer.save_model(f"{OUTPUT_DIR}/distilbert_base_final")

    em, f1 = evaluate_model(model, tokenizer, datasets_dict["validation"], config)
    print(f"RESULTS [DistilBERT Fine-Tuned]: EM = {em:.2f} | F1 = {f1:.2f}")
    return em, f1

if __name__ == "__main__":
    raw_datasets = load_extractive_qa_dataset(DATA_PATH)
    zs_em, zs_f1 = run_experiment_1_zeroshot(raw_datasets)
    ft_em, ft_f1 = run_experiment_2_finetune_distilbert(raw_datasets)

    print("\n" + "="*40)
    print("FINAL COMPARISON")
    print("="*40)
    print(f"{'Model':<30} | {'EM':<10} | {'F1':<10}")
    print("-" * 56)
    print(f"{'DistilBERT-SQuAD (Zero-Shot)':<30} | {zs_em:.2f}       | {zs_f1:.2f}")
    print(f"{'DistilBERT-Base (Fine-Tuned)':<30} | {ft_em:.2f}       | {ft_f1:.2f}")
    print("="*40)