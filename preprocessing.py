"""Prepare masked conditional-statement examples from the original CodeXGLUE CSV splits."""
from pathlib import Path
import argparse
import pandas as pd
from code_utils import mask_target_block


def process_split(source: Path, destination: Path) -> tuple[int, int]:
    df = pd.read_csv(source)
    required = {'cleaned_method', 'target_block'}
    if not required.issubset(df.columns):
        raise ValueError(f'{source}: missing columns {required - set(df.columns)}')
    masked = []
    kept = []
    skipped = 0
    for idx, row in df.iterrows():
        try:
            masked.append(mask_target_block(row['cleaned_method'], row['target_block']))
            kept.append(idx)
        except ValueError:
            skipped += 1
    output = df.loc[kept, ['cleaned_method', 'target_block']].copy()
    output['flattened_code'] = masked
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False)
    return len(output), skipped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', type=Path, default=Path('data/raw'))
    parser.add_argument('--output-dir', type=Path, default=Path('data/processed'))
    args = parser.parse_args()
    for split in ('train', 'valid', 'test'):
        src = args.input_dir / f'ft_{split}.csv'
        dst = args.output_dir / f'flattened_{split}.csv'
        n, skipped = process_split(src, dst)
        print(f'{split}: saved {n:,} examples to {dst}; skipped {skipped:,} without a matching target line')


if __name__ == '__main__':
    main()
