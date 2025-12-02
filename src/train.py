import torch
from transformers import (
    DistilBertForQuestionAnswering,
    TrainingArguments,
    Trainer,
    DefaultDataCollator
)

from dataset import (
        TokenizationConfig,
        build_tokenizer,
        load_extractive_qa_dataset,
        tokenize_training_dataset,
        tokenize_validation_dataset
)

model_checkpoint = "distilbert-base-cased"
datasets = load_extractive_qa_dataset('../data/llm_annotated_draft.csv')
tokenizer = build_tokenizer("distilbert-base-cased")
config = TokenizationConfig()
model = DistilBertForQuestionAnswering.from_pretrained(model_checkpoint)
tokenizedTrain = tokenize_training_dataset(datasets["train"], tokenizer, config)
tokenizedValidation = tokenize_validation_dataset(datasets["validation"], tokenizer, config)

training_args = TrainingArguments(
    output_dir="qa_model_output",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    eval_strategy="epoch",
    num_train_epochs=15,
    weight_decay=0.01,
    save_total_limit=1,
    logging_steps=1,
    use_cpu=not torch.cuda.is_available()
)

data_collator = DefaultDataCollator()

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenizedTrain,
    eval_dataset=tokenizedValidation,
    processing_class=tokenizer,
    data_collator=data_collator,
)

trainer.train()
trainer.save_model("extractive_qa_distilbert_model")
