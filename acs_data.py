"""
Data loading and cleaning for the King County older-adult barriers project.

Pulls ACS 5-year tables B16004 (language), B18102 (hearing difficulty) and
B27010 (health insurance type) for King County census tracts from the Census
Data API, turns them into tract-level shares for adults 65+ together with
margins of error, and joins the result to the 2020 TIGER/Line tracts.

Variable codes are discovered from the API's own label metadata instead of
being typed in by hand, so a wrong row number cannot silently corrupt the
results. The Census API key is read from the CENSUS_API_KEY environment
variable so that it never ends up in the repository.

Note: B16004 covers the population 5+ while B18102 covers the civilian
noninstitutionalized population, so each share uses its own table's 65+
denominator.
"""

import json
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

ACS_YEAR = 2024
STATE = "53"
COUNTY = "033"
API_ROOT = f"https://api.census.gov/data/{ACS_YEAR}/acs/acs5"
TRACT_URL = (
    "https://www2.census.gov/geo/tiger/TIGER2020/TRACT/"
    "tl_2020_53_tract.zip"
)
DATA_DIR = "data"
RAW_CSV = os.path.join(DATA_DIR, "acs_raw.csv")
SPEC_JSON = os.path.join(DATA_DIR, "variable_spec.json")
TRACT_ZIP = os.path.join(DATA_DIR, "tl_2020_53_tract.zip")

MAX_VARS_PER_CALL = 20
# The Census uses large negative numbers (e.g. -666666666) as flags for
# "no estimate", so anything below this cutoff is treated as missing.
MISSING_CUTOFF = -100000

LANGUAGE_KEYWORDS = {
    "spanish": "Speak Spanish:",
    "indo_european": "Speak other Indo-European languages:",
    "asian_pacific": "Speak Asian and Pacific Island languages:",
    "other": "Speak other languages:",
}


# ---------------------------------------------------------------------------
# Variable discovery
# ---------------------------------------------------------------------------

def fetch_labels(table):
    """
    Returns a dict mapping each estimate variable code of the table
    (e.g. "B16004_046") to its full label.
    """
    url = f"{API_ROOT}/groups/{table}.json"
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    variables = resp.json()["variables"]
    labels = {}
    for code, info in variables.items():
        label = info.get("label", "")
        if code.endswith("E") and label.startswith("Estimate!!"):
            labels[code[:-1]] = label
    return labels


def select_codes(labels, include=(), exclude=(), endswith=None,
                 expected=None):
    """
    Returns the sorted variable codes whose label contains every string in
    include, none of the strings in exclude, and (optionally) ends with
    endswith. If expected is given, raises ValueError unless exactly that
    many codes match, so a label change fails loudly.
    """
    found = []
    for code, label in labels.items():
        if not all(text in label for text in include):
            continue
        if any(text in label for text in exclude):
            continue
        if endswith is not None and not label.endswith(endswith):
            continue
        found.append(code)
    found.sort()
    if expected is not None and len(found) != expected:
        raise ValueError(
            f"Expected {expected} variables for include={include}, "
            f"endswith={endswith}, found {len(found)}: "
            f"{[(c, labels[c]) for c in found]}"
        )
    return found


def discover_variables():
    """
    Returns a dict describing which variable codes make up every measure.
    """
    lang = fetch_labels("B16004")
    hear = fetch_labels("B18102")
    ins = fetch_labels("B27010")

    spec = {}
    spec["lang_pop"] = select_codes(
        lang, endswith="!!65 years and over:", expected=1)
    spec["limited"] = {}
    for group, keyword in LANGUAGE_KEYWORDS.items():
        spec["limited"][group] = select_codes(
            lang,
            include=["65 years and over:", keyword, 'English "'],
            exclude=["very well"],
            expected=3,
        )
    spec["hearing_with"] = [
        code
        for age in ["65 to 74 years:", "75 years and over:"]
        for code in select_codes(
            hear, include=[age, "With a hearing difficulty"])
    ]
    spec["hearing_total"] = (
        select_codes(hear, endswith="!!65 to 74 years:", expected=2)
        + select_codes(hear, endswith="!!75 years and over:", expected=2)
    )
    if len(spec["hearing_with"]) != 4:
        raise ValueError(f"Unexpected hearing codes: {spec['hearing_with']}")
    spec["ins_pop"] = select_codes(
        ins, endswith="!!65 years and over:", expected=1)
    spec["medicare_only"] = select_codes(
        ins, include=["65 years and over:", "Medicare coverage only"],
        expected=1)
    spec["medicare_medicaid"] = select_codes(
        ins, include=["65 years and over:", "Medicare and Medicaid"],
        expected=1)
    return spec


def all_codes(spec):
    """Returns the sorted list of every variable code the spec uses."""
    codes = set()
    for key, value in spec.items():
        if key == "limited":
            for group_codes in value.values():
                codes.update(group_codes)
        else:
            codes.update(value)
    return sorted(codes)


# ---------------------------------------------------------------------------
# Census API pull and cleaning
# ---------------------------------------------------------------------------

def fetch_raw(codes, key):
    """
    Pulls the estimate (E) and margin of error (M) of every code for all
    King County tracts. Returns one row per tract with a geoid column.
    """
    frames = []
    for i in range(0, len(codes), MAX_VARS_PER_CALL):
        chunk = codes[i:i + MAX_VARS_PER_CALL]
        cols = [f"{code}{suffix}" for code in chunk for suffix in "EM"]
        params = {
            "get": "NAME," + ",".join(cols),
            "for": "tract:*",
            "in": f"state:{STATE} county:{COUNTY}",
            "key": key,
        }
        resp = requests.get(API_ROOT, params=params, timeout=60)
        resp.raise_for_status()
        rows = resp.json()
        frame = pd.DataFrame(rows[1:], columns=rows[0])
        frames.append(frame.set_index(["NAME", "state", "county", "tract"]))
    raw = pd.concat(frames, axis=1).reset_index()
    raw["geoid"] = build_geoid(raw)
    return clean_raw(raw)


def build_geoid(df):
    """Returns the 11-character tract GEOID: state + county + tract."""
    return df["state"] + df["county"] + df["tract"]


def clean_raw(raw):
    """
    Converts every estimate/margin column to numbers and replaces the
    Census missing-value flags with NaN.
    """
    raw = raw.copy()
    for col in raw.columns:
        if col[0] == "B" and col[-1] in "EM" and "_" in col:
            raw[col] = pd.to_numeric(raw[col], errors="coerce")
            raw.loc[raw[col] < MISSING_CUTOFF, col] = np.nan
    return raw


# ---------------------------------------------------------------------------
# Estimates, margins of error and shares
# ---------------------------------------------------------------------------

def sum_estimates(raw, codes):
    """
    Adds up the estimates of several variables. The margin of error of a
    sum is the square root of the sum of the squared margins.
    """
    est = raw[[f"{c}E" for c in codes]].sum(axis=1, min_count=1)
    moe_sq = (raw[[f"{c}M" for c in codes]] ** 2).sum(axis=1, min_count=1)
    return est, np.sqrt(moe_sq)


def proportion(num, num_moe, den, den_moe):
    """
    Returns (share, margin of error of the share) for num / den, using the
    Census Bureau's formula for derived proportions. Falls back to the
    ratio formula when the proportion formula's square root would be of a
    negative number. Rows where den is 0 or missing give NaN.
    """
    den = den.where(den > 0)
    share = num / den
    proportion_form = num_moe ** 2 - (share ** 2) * den_moe ** 2
    ratio_form = num_moe ** 2 + (share ** 2) * den_moe ** 2
    inside = proportion_form.where(proportion_form >= 0, ratio_form)
    return share, np.sqrt(inside) / den


def build_measures(raw, spec):
    """
    Returns one row per tract with the 65+ population, each share and its
    margin of error.
    """
    out = raw[["geoid", "NAME"]].copy()
    pop, pop_moe = sum_estimates(raw, spec["lang_pop"])
    out["pop65"] = pop
    out["pop65_moe"] = pop_moe

    limited_codes = [c for g in spec["limited"].values() for c in g]
    num, num_moe = sum_estimates(raw, limited_codes)
    out["limited_n"] = num
    out["limited_share"], out["limited_share_moe"] = proportion(
        num, num_moe, pop, pop_moe)
    for group, codes in spec["limited"].items():
        g_num, g_moe = sum_estimates(raw, codes)
        out[f"limited_{group}_share"], out[f"limited_{group}_moe"] = (
            proportion(g_num, g_moe, pop, pop_moe))

    h_pop, h_pop_moe = sum_estimates(raw, spec["hearing_total"])
    h_num, h_num_moe = sum_estimates(raw, spec["hearing_with"])
    out["hearing_pop65"] = h_pop
    out["hearing_n"] = h_num
    out["hearing_share"], out["hearing_share_moe"] = proportion(
        h_num, h_num_moe, h_pop, h_pop_moe)

    i_pop, i_pop_moe = sum_estimates(raw, spec["ins_pop"])
    for name in ["medicare_only", "medicare_medicaid"]:
        i_num, i_num_moe = sum_estimates(raw, spec[name])
        out[f"{name}_share"], out[f"{name}_share_moe"] = proportion(
            i_num, i_num_moe, i_pop, i_pop_moe)
    return out


def top_quartile(series):
    """
    Returns a boolean Series that is True where the value is at or above
    the 75th percentile of the non-missing values. Missing stays False.
    """
    cutoff = series.quantile(0.75)
    return series >= cutoff


# ---------------------------------------------------------------------------
# Loading everything
# ---------------------------------------------------------------------------

def load_measures(refresh=False):
    """
    Returns the tract-level measures, using cached files in data/ unless
    refresh is True. Needs CENSUS_API_KEY set when it has to download.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    cached = os.path.exists(RAW_CSV) and os.path.exists(SPEC_JSON)
    if refresh or not cached:
        key = os.environ.get("CENSUS_API_KEY")
        if not key:
            raise RuntimeError("Set the CENSUS_API_KEY environment variable.")
        spec = discover_variables()
        raw = fetch_raw(all_codes(spec), key)
        raw.to_csv(RAW_CSV, index=False)
        with open(SPEC_JSON, "w") as f:
            json.dump(spec, f, indent=2)
    raw = pd.read_csv(RAW_CSV, dtype={
        "geoid": str, "state": str, "county": str, "tract": str})
    with open(SPEC_JSON) as f:
        spec = json.load(f)
    return build_measures(raw, spec)


def load_tracts():
    """Returns the 2020 King County tract polygons (GEOID + geometry)."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(TRACT_ZIP):
        resp = requests.get(TRACT_URL, timeout=300)
        resp.raise_for_status()
        with open(TRACT_ZIP, "wb") as f:
            f.write(resp.content)
    tracts = gpd.read_file(TRACT_ZIP)
    tracts = tracts[tracts["COUNTYFP"] == COUNTY]
    return tracts[["GEOID", "geometry"]].reset_index(drop=True)


def join_measures(tracts, measures):
    """
    Joins the measures to the tract polygons on GEOID. Raises if any
    measure row has no matching tract or if the join changes the number
    of tracts.
    """
    unmatched = set(measures["geoid"]) - set(tracts["GEOID"])
    if unmatched:
        raise ValueError(f"{len(unmatched)} ACS tracts have no polygon")
    joined = tracts.merge(
        measures, left_on="GEOID", right_on="geoid",
        how="left", validate="one_to_one")
    if len(joined) != len(tracts):
        raise ValueError("Join changed the number of tracts")
    return joined


def load_joined(refresh=False):
    """Returns the tract polygons with all measures attached."""
    return join_measures(load_tracts(), load_measures(refresh))
