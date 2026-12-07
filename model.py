"""Fine-tune CodeT5-small to reconstruct masked Python conditional statements."""
import argparse
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

BASE_MODEL = 'Salesforce/codet5-small'


def load_splits(data_dir: Path) -> DatasetDict:
    splits = {}
    for name, file_part in [('train', 'train'), ('validation', 'valid'), ('test', 'test')]:
        csv_path = data_dir / f'flattened_{file_part}.csv'
        df = pd.read_csv(csv_path)
        if not {'flattened_code', 'target_block'}.issubset(df.columns):
            raise ValueError(f'{csv_path}: expected flattened_code and target_block columns')
        df = df[['flattened_code', 'target_block']].dropna()
        splits[name] = Dataset.from_pandas(df, preserve_index=False)
    return DatasetDict(splits)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, default=Path('data/processed'))
    p.add_argument('--output-dir', type=Path, default=Path('output_model'))
    p.add_argument('--epochs', type=int, default=7, help='2025 Colab notebook set seven epochs')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--learning-rate', type=float, default=5e-5)
    p.add_argument('--max-length', type=int, default=256)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)
    if '<mask>' not in tokenizer.get_vocab():
        tokenizer.add_tokens(['<mask>'])
        model.resize_token_embeddings(len(tokenizer))

    ds = load_splits(args.data_dir)
    def encode(batch):
        inputs = tokenizer(batch['flattened_code'], max_length=args.max_length, truncation=True)
        targets = tokenizer(text_target=batch['target_block'], max_length=args.max_length, truncation=True)
        inputs['labels'] = targets['input_ids']
        return inputs
    encoded = ds.map(encode, batched=True, remove_columns=ds['train'].column_names)
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.output_dir),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        eval_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='eval_loss',
        greater_is_better=False,
        save_total_limit=2,
        logging_strategy='epoch',
        report_to='none',
        seed=args.seed,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=encoded['train'],
        eval_dataset=encoded['validation'],
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model),
        processing_class=tokenizer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()
    metrics = trainer.evaluate(encoded['test'])
    print('Test-set teacher-forced loss:', metrics.get('eval_loss'))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f'Saved the best checkpoint to {args.output_dir}')


if __name__ == '__main__':
    main()
