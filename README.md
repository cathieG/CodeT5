# CodeT5 for Masked Conditional Statement Generation

**CSCI 420: Generative AI for Software Development**

**Date: Spring 2025**  

**Contributors:** Cathy Gao and Joshua Vasquez

**Python Code Generation · Transformer · Fine-Tuning**  

## Overview

This project explores whether a pretrained code language model can reconstruct missing conditional statements in Python functions. We fine-tuned **[CodeT5-small](https://huggingface.co/Salesforce/codet5-small)**, an encoder–decoder Transformer, to predict an `if` statement given the surrounding code with that statement replaced by `<mask>`.

Using a professor-provided dataset, we built a pipeline for preparing masked code, fine-tuning CodeT5, and evaluating generated statements against their original references. The project investigates both the promise of pretrained models for code completion and the difficulty of evaluating generated code beyond surface-level text similarity.

## How it works

```text
Python function
      ↓
Replace the target if-statement with <mask>
      ↓
Flatten and tokenize the code
      ↓
Fine-tune CodeT5-small
      ↓
Generate the missing if-statement
      ↓
Compare the prediction with the reference
```

## Implementation

**Dataset preparation.** The assignment provided **50,000 training examples**, **5,000 validation examples**, and **5,000 test examples**. We replaced target conditional statements with `<mask>`, flattened the surrounding code, and tokenized the input and target statements using the CodeT5 tokenizer.

**Model fine-tuning.** We used Hugging Face Transformers to fine-tune `Salesforce/codet5-small`, with a training batch size of **32**, evaluation batch size of **64**, and learning rate of **5 × 10⁻⁵**. The reported experiment selected the model with the lowest evaluation loss, using early stopping with patience of two epochs. The original report states that the lowest evaluation loss was obtained after **seven epochs**.

**Evaluation.** On the test set, the model generated a conditional statement for each masked Python function. Predictions were compared against their reference statements using exact match, BLEU-4, and CodeBLEU-related outputs. The saved predictions are available in [`testset-results.csv`](testset-results.csv).

## Results

| Measure | Recorded result |
| --- | ---: |
| Best reported evaluation loss | **0.0326343** |
| Test examples | **5,000** |
| Exact matches | **1,492** |
| Exact-match rate | **29.84%** |

The model reproduced the reference conditional statement exactly in approximately **three out of ten** test cases. Exact match is strict: a valid alternative statement still counts as different if its text does not match the reference.

The original report also compares BLEU-4 and CodeBLEU scores. However, the Colab evaluation used a **Java** CodeBLEU setting for **Python** code, so the saved CodeBLEU scores should not be interpreted as validated Python CodeBLEU results. The saved BLEU-4 scores are per-example scores, not a single corpus-level BLEU score.

These findings highlight the distinction between generating similar code and verifying that code has the intended syntax and behavior.

## Repository contents

| Path | Description |
| --- | --- |
| [`preprocessing.py`](preprocessing.py) | Creates flattened, masked training, validation, and test examples |
| [`model.py`](model.py) | Fine-tunes CodeT5-small and saves the selected model |
| [`evaluation.py`](evaluation.py) | Generates predictions using a saved fine-tuned checkpoint |
| [`code_utils.py`](code_utils.py) | Shared masking and exact-match utilities |
| [`colab/`](colab/) | Notebooks used for the original experiment |
| [`data/raw/`](data/raw/) | Professor-provided assignment data |
| [`data/processed/`](data/processed/) | Preprocessed data splits available in the repository |
| [`testset-results.csv`](testset-results.csv) | Original test predictions and recorded metrics |
| [`CSCI_420_Assignment2_Report.pdf`](CSCI_420_Assignment2_Report.pdf) | Full assignment report and results |

## Setup and usage

Use a compatible Python, PyTorch, and Hugging Face Transformers environment. The standalone scripts provide a command-line workflow; the Colab notebooks document the original experiment.

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

From the repository root, ensure the input CSV files are present at `data/raw/ft_train.csv`, `data/raw/ft_valid.csv`, and `data/raw/ft_test.csv`. Then run:

```bash
python preprocessing.py
python model.py --data-dir data/processed --output-dir output_model
python evaluation.py --checkpoint output_model --test-csv data/processed/flattened_test.csv
```

To evaluate only ten examples as a quick inference check, add `--limit 10` to the final command. New evaluation outputs are saved under `outputs/` and do not overwrite the original `testset-results.csv`.

**Reproducibility note:** The original fine-tuned checkpoint is not included. The standalone preprocessing also skips examples when a target conditional statement cannot be found as a complete line; consequently, a new run may use a different number of examples or produce different results from the original Colab experiment. Full fine-tuning may require GPU resources.

## Reflection

This project provided hands-on experience adapting a pretrained Transformer to a code-generation task, preparing specialized training data, and interpreting multiple evaluation metrics. One key lesson is that **text similarity alone does not establish whether generated code is syntactically valid, functionally correct, or semantically equivalent** to the reference.

For further methodological details, results, contributor information, and the original AI-tool disclosure, see the [assignment report](CSCI_420_Assignment2_Report.pdf).
