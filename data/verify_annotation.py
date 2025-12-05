import csv
import torch
from transformers import pipeline
from tqdm import tqdm

INPUT_FILE = "data/llm_annotated_draft.csv"
VERIFIER_MODEL_NAME = "bert-large-uncased-whole-word-masking-finetuned-squad"
VERIFIED_FILE = "data/extractive_qa.csv"

def verify_annotations():
    device = 0 if torch.cuda.is_available() else -1
    verifier_pipeline = pipeline(
        "question-answering",
        model=VERIFIER_MODEL_NAME,
        tokenizer=VERIFIER_MODEL_NAME,
        device=device
    )

    with open(INPUT_FILE, 'r', encoding='utf-8') as f_in:
        reader = csv.reader(f_in)
        header = next(reader) # [id, question, context, answer_text, answer_start, answer_end]
        rows = list(reader)

    with open(VERIFIED_FILE, 'w', newline='', encoding='utf-8') as f_verified:
        verified_writer = csv.writer(f_verified)
        verified_writer.writerow(header)
        verified_count = 0

        for row in tqdm(rows, desc="Verifying"):
            q_id, question, context, model_a_text, _, _ = row

            try:
                result_b = verifier_pipeline(question=question, context=context)
                model_b_text = result_b['answer'].strip()

                if model_a_text == model_b_text:
                    verified_writer.writerow(row)
                    verified_count += 1

            except Exception as e:
                print(f"Row {q_id}. Error: {e}")

    print(f"{verified_count} records verified and saved to '{VERIFIED_FILE}'.")

if __name__ == "__main__":
    verify_annotations()