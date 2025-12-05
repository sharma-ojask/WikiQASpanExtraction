import csv
from datasets import load_dataset

def prepare_data_for_annotation():
    ds = load_dataset("microsoft/wiki_qa")
    output_filename = "data/data_for_annotation.csv"
    record_count = 0

    with open(output_filename, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["id", "question", "context"])

        for split in ds.keys():
            print(f"Processing split: {split}")

            filtered_split = ds[split].filter(lambda example: example['label'] == 1)

            for record in filtered_split:
                question_id = record['question_id']
                question = record['question']
                context = record['answer']

                writer.writerow([question_id, question, context])
                record_count += 1

    print(f"\nSuccessfully processed {record_count} records with label=1 and saved to '{output_filename}'.")

if __name__ == "__main__":
    prepare_data_for_annotation()
