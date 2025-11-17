import csv
import torch
from transformers import pipeline
from tqdm import tqdm

INPUT_FILE = "data/llm_annotated_draft.csv"
VERIFIER_MODEL_NAME = "bert-large-uncased-whole-word-masking-finetuned-squad"
VERIFIED_FILE = "data/extractive_qa.csv"

def verify_annotations():
    """
    Uses a second, different QA model to cross-verify the draft annotations.
    """

    device = 0 if torch.cuda.is_available() else -1
    print(f"Loading verifier model '{VERIFIER_MODEL_NAME}' on device {device}...")
    verifier_pipeline = pipeline(
        "question-answering",
        model=VERIFIER_MODEL_NAME,
        tokenizer=VERIFIER_MODEL_NAME,
        device=device
    )
    print("Verifier model loaded.")

    try:
        with open(INPUT_FILE, 'r', encoding='utf-8') as f_in:
            reader = csv.reader(f_in)
            header = next(reader) # [id, question, context, answer_text, answer_start, answer_end]
            rows = list(reader)
    except FileNotFoundError:
        print(f"ERROR: Input file not found: {INPUT_FILE}")
        return

    with open(VERIFIED_FILE, 'w', newline='', encoding='utf-8') as f_verified:

        verified_writer = csv.writer(f_verified)

        verified_writer.writerow(header)

        print(f"Verifying {len(rows)} records from '{INPUT_FILE}'...")
        verified_count = 0

        for row in tqdm(rows, desc="Verifying"):
            q_id, question, context, model_a_text, model_a_start, model_a_end = row

            try:
                result_b = verifier_pipeline(question=question, context=context)
                model_b_text = result_b['answer'].strip()

                if model_a_text == model_b_text:
                    # Models in agreement. Auto-verified.
                    verified_writer.writerow(row)
                    verified_count += 1

            except Exception as e:
                print(f"Warning: Failed to process row {q_id}. Error: {e}")

    print(f"  {verified_count} records auto-verified and saved to '{VERIFIED_FILE}'.")

if __name__ == "__main__":
    verify_annotations()