"""Unit tests for NQ Open normalizer functions."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "readiness"))
from metrics_collector import _normalize_nq, _exact_match_nq, _token_f1_nq, _success_match


def test_punctuation_invariant():
    assert _exact_match_nq("14 December 1972 (UTC)", "14 December 1972 UTC") == 1.0

def test_articles_removed():
    assert _exact_match_nq("the moon", "moon") == 1.0

def test_case_insensitive():
    assert _exact_match_nq("Jane Austen", "jane austen") == 1.0

def test_partial_overlap_f1():
    f1 = _token_f1_nq("Jane Austen", "written by Jane Austen")
    assert f1 > 0.5, f"Expected F1 > 0.5, got {f1}"

def test_no_overlap():
    assert _token_f1_nq("Charles Dickens", "Jane Austen") == 0.0

def test_empty_inputs():
    assert _exact_match_nq("", "anything") == 0.0
    assert _exact_match_nq("anything", "") == 0.0
    assert _token_f1_nq("", "anything") == 0.0

def test_success_match_returns_float():
    result = _success_match("Jane Austen", "jane austen")
    assert isinstance(result, float)
    assert result == 1.0

def test_identical_strings():
    assert _token_f1_nq("hello world", "hello world") == 1.0

def test_bag_semantics():
    # "hello hello" vs "hello" -- Counter intersection gives 1 overlap
    f1 = _token_f1_nq("hello hello", "hello")
    # precision = 1/2, recall = 1/1, F1 = 2/3
    assert abs(f1 - 2/3) < 0.01


if __name__ == "__main__":
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for t in tests:
        try:
            t()
            print(f"[PASS] {t.__name__}")
        except AssertionError as e:
            print(f"[FAIL] {t.__name__}: {e}")
            sys.exit(1)
    print(f"\nAll {len(tests)} tests passed.")
