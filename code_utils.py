"""Small dependency-free helpers for preparing and inspecting code-completion data."""
import re


def mask_target_block(cleaned_method: str, target_block: str) -> str:
    """Replace matching target lines with <mask>, preserving the assignment's matching rule.

    Raises ValueError instead of silently treating an unchanged example as masked.
    """
    target = str(target_block).replace(' ', '')
    if not target:
        raise ValueError('Empty target_block')
    replaced = False
    parts = []
    for line in str(cleaned_method).splitlines():
        if line.replace(' ', '') == target:
            parts.append('<mask>')
            replaced = True
        else:
            parts.append(line)
    if not replaced:
        raise ValueError('Target block not found as a complete line')
    return re.sub(r'\s+', ' ', ' '.join(parts)).strip()


def exact_match_rate(predictions: list[str], references: list[str]) -> float:
    """Return an exact-match fraction between zero and one."""
    if len(predictions) != len(references):
        raise ValueError('Predictions and references must have the same length')
    if not predictions:
        raise ValueError('No predictions to evaluate')
    return sum(a == b for a, b in zip(predictions, references)) / len(predictions)
