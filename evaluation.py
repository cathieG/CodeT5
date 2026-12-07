"""Evaluate generation from a saved fine-tuned CodeT5 checkpoint.

Historical testset-results.csv is not overwritten unless explicitly passed as --output.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from code_utils import exact_match_rate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True, help='Directory produced by model.py (not the base model)')
    p.add_argument('--test-csv', type=Path, default=Path('data/processed/flattened_test.csv'))
    p.add_argument('--output', type=Path, default=Path('outputs/new_evaluation.csv'))
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--max-length', type=int, default=256)
    p.add_argument('--limit', type=int, default=None, help='Optional quick smoke-test limit')
    args = p.parse_args()
    if args.output.resolve() == Path('testset-results.csv').resolve():
        raise ValueError('Refusing to overwrite the preserved original results file')
    if not args.checkpoint.is_dir():
        raise FileNotFoundError(f'Fine-tuned checkpoint directory not found: {args.checkpoint}')
    df = pd.read_csv(args.test_csv)[['flattened_code', 'target_block']].dropna()
    if args.limit is not None:
        df = df.iloc[:args.limit]
    tokenizer = AutoTokenizer.from_pretrained(str(args.checkpoint))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(args.checkpoint))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()

    predictions = []
    inputs = df['flattened_code'].astype(str).tolist()
    references = df['target_block'].astype(str).tolist()
    for start in range(0, len(inputs), args.batch_size):
        batch = inputs[start:start + args.batch_size]
        encoded = tokenizer(batch, return_tensors='pt', padding=True, truncation=True,
                            max_length=args.max_length).to(device)
        with torch.inference_mode():
            generated = model.generate(**encoded, max_new_tokens=args.max_length)
        predictions.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))

    exact = exact_match_rate(predictions, references)
    result = pd.DataFrame({
        'Input': inputs,
        'Expected if condition': references,
        'Predicted if condition': predictions,
        'Exact Match': [a == b for a, b in zip(predictions, references)],
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    summary = {'examples': len(result), 'exact_match': exact}
    try:
        import sacrebleu
        summary['corpus_bleu'] = sacrebleu.corpus_bleu(predictions, [references]).score
    except ImportError:
        print('Optional sacrebleu not installed; corpus BLEU omitted.')
    summary_path = args.output.with_suffix('.metrics.json')
    summary_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print(f'Saved predictions to {args.output} and metrics to {summary_path}')


if __name__ == '__main__':
    main()
