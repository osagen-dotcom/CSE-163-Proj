"""
Tests for analysis.py. These use small hand-built data where the correct
answer is known, and never touch the network.

Run with:  python3 test_analysis.py   (or: pytest)
"""

import math

import numpy as np
import pandas as pd

import analysis

EIGHT = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


def test_standard_errors():
    assert math.isclose(analysis.standard_errors([16.45])[0], 10.0)


def test_top_quartile_flags_ignores_missing():
    flags = analysis.top_quartile_flags(EIGHT + [np.nan])
    assert list(flags) == [False] * 6 + [True, True, False]


def test_draw_shares_stay_between_zero_and_one():
    rng = np.random.default_rng(1)
    draw = analysis.draw_shares([0.01, 0.99, 0.5], np.array([5.0] * 3), rng)
    assert draw.min() >= 0
    assert draw.max() <= 1


def test_draw_shares_keep_missing():
    rng = np.random.default_rng(1)
    draw = analysis.draw_shares([np.nan, 0.5], np.array([0.1, 0.1]), rng)
    assert math.isnan(draw[0])
    assert not math.isnan(draw[1])


def test_stability_is_one_or_zero_without_margins():
    zero = [0.0] * 8
    stability = analysis.simulate_stability(EIGHT, zero, EIGHT, zero, 50)
    assert list(stability) == [0.0] * 6 + [1.0, 1.0]


def test_stability_drops_for_a_noisy_borderline_tract():
    margins = [0.0] * 8
    margins[5] = 0.5
    stability = analysis.simulate_stability(
        EIGHT, margins, EIGHT, margins, 300)
    assert 0 < stability[5] < 1


def test_stability_is_repeatable():
    margins = [0.2] * 8
    first = analysis.simulate_stability(EIGHT, margins, EIGHT, margins, 100)
    second = analysis.simulate_stability(EIGHT, margins, EIGHT, margins, 100)
    assert list(first) == list(second)


def test_composite_flags_and_missing_rows():
    frame = pd.DataFrame({"a": EIGHT + [np.nan], "b": EIGHT + [0.9]})
    flags = analysis.composite_flags(frame, ["a", "b"])
    assert list(flags) == [False] * 6 + [True, True, False]


def test_compare_flags():
    entering, leaving = analysis.compare_flags(
        [True, True, False, False], [True, False, True, False])
    assert list(entering) == [False, False, True, False]
    assert list(leaving) == [False, True, False, False]


def test_run_analysis_small_example():
    zero = [0.0] * 8
    data = pd.DataFrame({
        "limited_share": EIGHT, "limited_share_moe": zero,
        "hearing_share": EIGHT, "hearing_share_moe": zero,
        "medicare_only_share": EIGHT[::-1],
    })
    result = analysis.run_analysis(data, 20)
    assert list(result["both_top"]) == [False] * 6 + [True, True]
    assert list(result["stability"]) == [0.0] * 6 + [1.0, 1.0]
    assert result["score2_top"].sum() == 2
    assert result["score3_top"].sum() == 2
    # reversing the Medicare measure pushes the lowest tracts into the top
    assert result["enters"].sum() == result["leaves"].sum()
    assert len(data.columns) == 5


def main():
    tests = [(name, func) for name, func in globals().items()
             if name.startswith("test_") and callable(func)]
    for name, func in tests:
        func()
        print(f"passed: {name}")
    print(f"\nAll {len(tests)} tests passed.")


if __name__ == "__main__":
    main()
