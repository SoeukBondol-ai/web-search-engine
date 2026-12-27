import pytest

from webdev_search.evaluation.significance import paired_randomization_test


def test_no_difference_is_not_significant() -> None:
    assert paired_randomization_test([0.0] * 20) == 1.0


def test_a_consistent_gain_is_significant_and_a_balanced_one_is_not() -> None:
    assert paired_randomization_test([0.1] * 20) < 0.001
    assert paired_randomization_test([0.1, -0.1] * 10) == pytest.approx(1.0)


def test_small_samples_match_the_exact_p_value() -> None:
    # Of the 8 sign patterns of three equal gains, 2 are as extreme as the observed one.
    assert paired_randomization_test([1.0, 1.0, 1.0]) == pytest.approx(2 / 8, abs=0.02)
