import csv
import torch
from transformers import pipeline
from tqdm import tqdm

MODEL_NAME = "deepset/roberta-base-squad2"
INPUT_FILE = "data/data_for_annotation.csv"
OUTPUT_FILE = "data/llm_annotated_draft.csv"
MAX_ANSWER_TO_CONTEXT_RATIO = 0.90

def auto_annotate():
    device = 0 if torch.cuda.is_available() else -1
    qa_pipeline = pipeline(
        "question-answering",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        device=device
    )
    print("Loaded model.")

    with open(INPUT_FILE, 'r', encoding='utf-8') as f_in:
        reader = csv.reader(f_in)
        header = next(reader) # header: [id, question, context]
        rows = list(reader)

    output_header = header + ["answer_text", "answer_start", "answer_end"]
    skipped_count = 0

    with open(OUTPUT_FILE, 'w', newline='', encoding='utf-8') as f_out:
        writer = csv.writer(f_out)
        writer.writerow(output_header)

        for row in tqdm(rows, desc="Annotating"):
            q_id, question, context = row

            if not context or not question:
                skipped_count += 1
                continue

            try:
                result = qa_pipeline(question=question, context=context)

                answer_text = result['answer'].strip()
                answer_start = result['start']
                answer_end = result['end']

                if not answer_text:
                    skipped_count += 1
                    continue

                answer_len = len(answer_text)
                context_len = len(context)

                if (answer_len / context_len) > MAX_ANSWER_TO_CONTEXT_RATIO:
                    skipped_count += 1
                    continue

                writer.writerow([q_id, question, context, answer_text, answer_start, answer_end])

            except Exception as e:
                skipped_count += 1

    print(f"Draft annotations saved to '{OUTPUT_FILE}'.")
    print(f"Skipped {skipped_count} records due to failure.")

if __name__ == "__main__":
    auto_annotate()
