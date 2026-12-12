"""
Tests for acs_data.py. These use small hand-built data so every expected
value can be checked by hand, and they never touch the network.

Run with:  python test_acs_data.py   (or: pytest)
"""

import math

import numpy as np
import pandas as pd

import acs_data

FAKE_LABELS = {
    "T_001": 'Estimate!!Total:!!65 years and over:',
    "T_002": 'Estimate!!Total:!!65 years and over:!!Speak Spanish:',
    "T_003": 'Estimate!!Total:!!65 years and over:!!Speak Spanish:'
             '!!Speak English "very well"',
    "T_004": 'Estimate!!Total:!!65 years and over:!!Speak Spanish:'
             '!!Speak English "well"',
    "T_005": 'Estimate!!Total:!!5 to 17 years:!!Speak Spanish:'
             '!!Speak English "well"',
}


def test_build_geoid():
    df = pd.DataFrame({"state": ["53"], "county": ["033"],
                       "tract": ["000100"]})
    assert acs_data.build_geoid(df).iloc[0] == "53033000100"


def test_clean_raw_flags():
    raw = pd.DataFrame({"B16004_046E": ["10", "-666666666", "x"],
                        "B16004_046M": ["3", "-555555555", "4"],
                        "NAME": ["a", "b", "c"]})
    cleaned = acs_data.clean_raw(raw)
    assert cleaned["B16004_046E"].iloc[0] == 10
    assert math.isnan(cleaned["B16004_046E"].iloc[1])
    assert math.isnan(cleaned["B16004_046E"].iloc[2])
    assert math.isnan(cleaned["B16004_046M"].iloc[1])
    assert cleaned["NAME"].iloc[0] == "a"


def test_sum_estimates():
    raw = pd.DataFrame({"A_001E": [10.0], "A_001M": [3.0],
                        "A_002E": [20.0], "A_002M": [4.0]})
    est, moe = acs_data.sum_estimates(raw, ["A_001", "A_002"])
    assert est.iloc[0] == 30
    assert math.isclose(moe.iloc[0], 5.0)  # sqrt(9 + 16)


def test_proportion():
    num = pd.Series([50.0])
    den = pd.Series([100.0])
    share, moe = acs_data.proportion(
        num, pd.Series([10.0]), den, pd.Series([5.0]))
    assert math.isclose(share.iloc[0], 0.5)
    # sqrt(10^2 - 0.5^2 * 5^2) / 100
    assert math.isclose(moe.iloc[0], math.sqrt(93.75) / 100)


def test_proportion_ratio_fallback():
    # proportion formula would be negative: 1 - 1 * 25 < 0
    share, moe = acs_data.proportion(
        pd.Series([100.0]), pd.Series([1.0]),
        pd.Series([100.0]), pd.Series([5.0]))
    assert math.isclose(share.iloc[0], 1.0)
    assert math.isclose(moe.iloc[0], math.sqrt(1 + 25) / 100)


def test_proportion_zero_denominator():
    share, moe = acs_data.proportion(
        pd.Series([0.0]), pd.Series([5.0]),
        pd.Series([0.0]), pd.Series([5.0]))
    assert math.isnan(share.iloc[0])
    assert math.isnan(moe.iloc[0])


def test_select_codes():
    codes = acs_data.select_codes(
        FAKE_LABELS,
        include=["65 years and over:", "Speak Spanish:", 'English "'],
        exclude=["very well"],
        expected=1)
    assert codes == ["T_004"]


def test_select_codes_wrong_count_raises():
    try:
        acs_data.select_codes(
            FAKE_LABELS, include=["Speak Spanish:"], expected=1)
    except ValueError:
        return
    raise AssertionError("Expected a ValueError")


def test_select_codes_endswith():
    codes = acs_data.select_codes(
        FAKE_LABELS, endswith="!!65 years and over:", expected=1)
    assert codes == ["T_001"]


def test_all_codes():
    spec = {"lang_pop": ["A_1"], "limited": {"x": ["A_2", "A_3"]},
            "hearing_with": ["B_1"]}
    assert acs_data.all_codes(spec) == ["A_1", "A_2", "A_3", "B_1"]


def test_top_quartile():
    series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, np.nan])
    flags = acs_data.top_quartile(series)
    assert list(flags[:8]) == [False] * 6 + [True] * 2
    assert not flags.iloc[8]


def test_join_checks_row_counts():
    tracts = pd.DataFrame({"GEOID": ["1", "2", "3"]})
    measures = pd.DataFrame({"geoid": ["1", "2"], "v": [1, 2]})
    joined = acs_data.join_measures(tracts, measures)
    assert len(joined) == 3
    assert math.isnan(joined.loc[joined["GEOID"] == "3", "v"].iloc[0])


def test_join_unmatched_measure_raises():
    tracts = pd.DataFrame({"GEOID": ["1"]})
    measures = pd.DataFrame({"geoid": ["1", "9"], "v": [1, 2]})
    try:
        acs_data.join_measures(tracts, measures)
    except ValueError:
        return
    raise AssertionError("Expected a ValueError")


def test_build_measures_small_example():
    spec = {
        "lang_pop": ["P_1"],
        "limited": {"spanish": ["L_1", "L_2"], "indo_european": ["L_3"],
                    "asian_pacific": ["L_4"], "other": ["L_5"]},
        "hearing_with": ["H_1"], "hearing_total": ["H_2"],
        "ins_pop": ["I_1"], "medicare_only": ["I_2"],
        "medicare_medicaid": ["I_3"],
    }
    cols = {}
    for code, est in [("P_1", 100), ("L_1", 5), ("L_2", 5), ("L_3", 10),
                      ("L_4", 0), ("L_5", 0), ("H_1", 30), ("H_2", 120),
                      ("I_1", 100), ("I_2", 40), ("I_3", 10)]:
        cols[f"{code}E"] = [float(est)]
        cols[f"{code}M"] = [5.0]
    raw = pd.DataFrame(cols)
    raw["geoid"] = ["53033000100"]
    raw["NAME"] = ["Tract 1"]
    out = acs_data.build_measures(raw, spec)
    assert math.isclose(out["limited_share"].iloc[0], 0.20)
    assert math.isclose(out["limited_spanish_share"].iloc[0], 0.10)
    assert math.isclose(out["hearing_share"].iloc[0], 0.25)
    assert math.isclose(out["medicare_only_share"].iloc[0], 0.40)
    assert out["limited_share_moe"].iloc[0] > 0


def main():
    tests = [(name, func) for name, func in globals().items()
             if name.startswith("test_") and callable(func)]
    for name, func in tests:
        func()
        print(f"passed: {name}")
    print(f"\nAll {len(tests)} tests passed.")


if __name__ == "__main__":
    main()
