import pytest
from code_utils import exact_match_rate, mask_target_block


def test_mask_exact_line():
    text = 'def f(x):\n    if x > 0:\n        return x'
    assert mask_target_block(text, 'if x > 0:') == 'def f(x): <mask> return x'


def test_mask_missing_target_rejected():
    with pytest.raises(ValueError):
        mask_target_block('def f():\n  pass', 'if x:')


def test_exact_match():
    assert exact_match_rate(['a', 'b', 'c'], ['a', 'x', 'c']) == pytest.approx(2 / 3)
