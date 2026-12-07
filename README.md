# CodeT5 for Masked Conditional Statement Generation

**CSCI 420: Gen AI in Software Development**

**Spring 2025**

**Python Code Generation**

This project fine-tunes **CodeT5-small**, a pretrained encoder–decoder Transformer, to generate missing `if` statements in source code. Given a Python method with a conditional line replaced by `<mask>`, the model predicts the missing line. The project uses code data from the CodeXGLUE assignment materials, preprocessing scripts, Hugging Face training, and held-out generated-code comparisons.

## How it works

```text
Python method + masked if-statement
          ↓
     Tokenization
          ↓
   CodeT5-small fine-tuning
          ↓
Predicted conditional statement
          ↓
Exact-match and code-similarity evaluation
```

The public repository includes the original [assignment report](CSCI_420_Assignment2_Report.pdf), [Colab notebooks](colab/), and [saved predictions](testset-results.csv). The notebooks and archived predictions document the **2025 submission**; the command-line scripts provide a more consistent way to run the same *kind* of task. Running those scripts constitutes a **new experiment** and does not reproduce or replace the historical results automatically.

## Recorded results

The saved [`testset-results.csv`](testset-results.csv) contains **5,000 test rows**, of which **1,492 (29.84%)** are marked as exact text matches. Exact match requires the generated conditional line to equal the reference line character-for-character.

The original notebook computed CodeBLEU using `--lang java` despite the test examples containing Python syntax, so the archived CodeBLEU column should **not** be treated as validated Python CodeBLEU. The original per-row BLEU scores were calculated on individual examples and should not be interpreted as a corpus-level BLEU score. These historical files are preserved for transparency.

## Files

| Path | Purpose |
| --- | --- |
| `preprocessing.py` | Mask target conditional lines and write processed CSV splits |
| `model.py` | Fine-tune CodeT5-small and save the best model/tokenizer |
| `evaluation.py` | Generate predictions from a specified fine-tuned checkpoint |
| `code_utils.py` | Reusable masking and exact-match helpers |
| `colab/` | Original Colab notebooks used in the 2025 project |
| `data/raw/`, `data/processed/` | Assignment data and included processed splits |
| `testset-results.csv` | Historical test predictions and per-example metrics |
| `CSCI_420_Assignment2_Report.pdf` | Original course report |

## Setup and usage

These scripts use Python 3.10+ and a compatible modern PyTorch / Transformers environment. The 2025 Colab notebook is preserved as the original experiment record; package versions here are intended for the cleaned command-line workflow, not as claims about the original environment.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Ensure `data/raw/ft_train.csv`, `ft_valid.csv`, and `ft_test.csv` exist. Run from the repository root:

```bash
python preprocessing.py
python model.py --data-dir data/processed --output-dir output_model
python evaluation.py --checkpoint output_model --test-csv data/processed/flattened_test.csv
```

New evaluation outputs are written under `outputs/` and will **not overwrite** the original `testset-results.csv`. To do a short inference smoke test, add `--limit 10` to the evaluation command. Full fine-tuning can require a GPU and significant computation.

### Important reproducibility notes

- The mask preprocessing uses the original project's line-matching approach. Examples where the target cannot be found as a complete line are now reported and skipped instead of silently creating unmasked inputs. This can change dataset counts versus the original experiment.
- The cleaned CLI defaults to **seven epochs** as configured in the original Colab notebook. The old standalone `model.py` had ten epochs instead; neither setting alone proves how many epochs actually completed because early stopping was enabled.
- New evaluation explicitly loads the **fine-tuned checkpoint** and reports exact match plus corpus BLEU where `sacrebleu` is installed. It does **not** silently reuse the original CodeBLEU scores.
- The historical checkpoint is not included in this repository. Reproducing the exact 2025 model weights or metrics is not guaranteed.

## Limitations

Text-level agreement is not equivalent to syntactic correctness, program execution, or semantic equivalence. Models can generate a valid alternative condition that differs from the reference, and a close textual match is not necessarily a correct program. CodeBLEU should be computed with Python-specific parsing and the correct evaluator before being used as a headline metric.
