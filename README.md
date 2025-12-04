# WikiQA Span Extraction

This project converts the WikiQA dataset into a span-extraction question-answering format and evaluates baseline models for extractive QA tasks.

## Overview

The project consists of three main components:

1. **Data Collection**: Converting WikiQA to extractive QA format through automated annotation
2. **Baseline Experiments**: Evaluating zero-shot and fine-tuned models
3. **Analysis**: Stratified evaluation by question type and data efficiency analysis

---

## 1. Data Collection Pipeline

The data collection process converts the WikiQA dataset (which contains question-answer pairs with relevance labels) into a span-extraction format where answers are character spans within the context.

### Step 1: Preprocessing (`data/preprocessing.py`)

Loads the WikiQA dataset from Hugging Face and filters for relevant examples (label=1):

```bash
python data/preprocessing.py
```

**Output**: `data/data_for_annotation.csv` with columns: `[id, question, context]`

### Step 2: Auto-Annotation (`data/annotate.py`)

Uses a pre-trained QA model (`deepset/roberta-base-squad2`) to automatically extract answer spans from the context:

```bash
python data/annotate.py
```

**Process**:
- For each question-context pair, the model predicts an answer span
- Filters out answers that are too long (>90% of context length)
- Skips empty or failed predictions

**Output**: `data/llm_annotated_draft.csv` with columns: `[id, question, context, answer_text, answer_start, answer_end]`

### Step 3: Verification (`data/verify_annotation.py`)

Verifies annotations using a second model (`bert-large-uncased-whole-word-masking-finetuned-squad`) to ensure quality:

```bash
python data/verify_annotation.py
```

**Process**:
- Runs a second QA model on the same question-context pairs
- Only keeps annotations where both models agree on the answer text
- This provides a form of consensus-based quality control

**Output**: `data/extractive_qa.csv` (final verified dataset)

---

## 2. Baseline Experiments

The baseline experiments compare zero-shot and fine-tuned models on the extractive QA task.

### Running Baselines (`src/run_baselines.py`)

```bash
cd src
python run_baselines.py
```

**Experiments**:

1. **Zero-Shot Baseline**: Evaluates `distilbert-base-cased-distilled-squad` (pre-trained on SQuAD) without fine-tuning
   - Uses the model as-is to establish a baseline performance

2. **Fine-Tuned Baseline**: Fine-tunes `distilbert-base-cased` on the WikiQA extractive QA dataset
   - Training configuration:
     - Learning rate: 1e-5
     - Batch size: 16
     - Epochs: 20
     - Evaluation after each epoch

**Metrics**: Exact Match (EM) and F1 score computed at the token level with normalization (lowercase, remove articles/punctuation)

**Output**: Prints comparison table showing EM and F1 for both models

---

## 3. Analysis Steps

The analysis pipeline performs deeper evaluation including stratified analysis by question type and data efficiency studies.

### Running Analysis (`src/run_analysis.py`)

```bash
cd src
python run_analysis.py
```

**Analysis Components**:

1. **Zero-Shot Evaluation**: Evaluates the pre-trained SQuAD model on the validation set

2. **Data Efficiency Study**: Trains models on progressively larger subsets of training data:
   - 0% (zero-shot baseline)
   - 10% of training data
   - 25% of training data
   - 50% of training data
   - 100% of training data
   
   For each fraction, the model is fine-tuned for 5 epochs with learning rate 2e-5.

3. **Stratified Analysis**: Breaks down performance by question type:
   - **Question Types**: `who`, `what`, `where`, `when`, `why`, `how`, `other`
   - Compares zero-shot vs. fine-tuned performance for each type
   - Shows F1 scores and improvement gains per category

**Output**: 
- Data efficiency report showing EM/F1 at each training fraction
- Stratified comparison table showing performance by question type

---
