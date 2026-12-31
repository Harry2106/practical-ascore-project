"""Bins, WOE, IV and PSI: used to choose features and to encode them.

Words used here
    Bin   a group of similar customers, for example "age 30 to 40"
    WOE   how safe a bin is. Above 0 = safer than average, below 0 = riskier
    IV    how useful a whole feature is. 0 = useless, higher = stronger
    PSI   how much the mix of customers has changed. 0 = no change

Example
    bins = fit_bins(train["AGE"])                    learn the bins, on train only
    binned = apply_bins(valid["AGE"], bins)          use the same bins on any data
    table = woe_table(apply_bins(train["AGE"], bins), train["TARGET"])
"""
import numpy as np
import pandas as pd

MAX_BINS = 10       # numbers: at most 10 groups of similar size
MIN_SHARE = 0.01    # a bin needs at least 1% of customers


# ---------- Step 1: learn the bins ----------

def fit_bins(values):
    """Learn the bins of one feature. Numbers give cut points, text gives a list of groups."""
    if pd.api.types.is_numeric_dtype(values):
        return find_cut_points(values)
    return find_common_groups(values)


def find_common_groups(values):
    """Text: keep the groups that have at least 1% of customers."""
    share = values.value_counts(normalize=True)
    return share[share >= MIN_SHARE].index.tolist()


def find_cut_points(values):
    """Numbers: choose where to cut. Example: [-inf, 30, 45, inf] means up to 30, 30 to 45, above 45."""
    known = values.dropna()

    if known.nunique() <= MAX_BINS:
        possible_cuts = np.sort(known.unique())                       # few values: one bin per value
    else:
        percentiles = np.arange(1, MAX_BINS) / MAX_BINS               # 0.1, 0.2, ... 0.9
        possible_cuts = np.unique(known.quantile(percentiles))        # many values: 10 groups of similar size

    # Keep a cut only if the bin before it and the bins after it are big enough
    cut_points = [-np.inf]
    share_at_last_cut = 0.0
    for cut in possible_cuts:
        share_below = (known <= cut).mean()
        bin_is_big_enough = share_below - share_at_last_cut >= MIN_SHARE
        rest_is_big_enough = 1 - share_below >= MIN_SHARE
        if bin_is_big_enough and rest_is_big_enough:
            cut_points.append(cut)
            share_at_last_cut = share_below

    cut_points.append(np.inf)
    return cut_points


# ---------- Step 2: put customers in the bins ----------

def apply_bins(values, bins):
    """Give each customer the name of their bin. Missing values get their own bin."""
    if pd.api.types.is_numeric_dtype(values):
        binned = pd.cut(values, bins, labels=bin_names(bins)).astype(object)
    else:
        is_known_group = values.isin(bins) | values.isna()
        binned = values.astype(object).where(is_known_group, "Other (rare groups)")

    return binned.where(values.notna(), "Missing")


def bin_names(cut_points):
    """[-inf, 30, 45, inf] -> ["1. <= 30", "2. 30 to 45", "3. > 45"]"""
    names = []
    for i in range(len(cut_points) - 1):
        low = cut_points[i]
        high = cut_points[i + 1]
        if low == -np.inf:
            text = f"<= {high:,.4g}"
        elif high == np.inf:
            text = f"> {low:,.4g}"
        else:
            text = f"{low:,.4g} to {high:,.4g}"
        names.append(f"{i + 1}. {text}")    # the number keeps names unique and in order
    return names


# ---------- Step 3: measure the risk of each bin ----------

def woe_table(binned, target):
    """One row per bin: customers, bad rate, WOE and IV. Target: 1 = bad, 0 = good."""
    table = target.groupby(binned).agg(customers="size", bads="sum")
    table["goods"] = table["customers"] - table["bads"]
    table["share"] = table["customers"] / len(target)
    table["bad_rate"] = table["bads"] / table["customers"]
    table["lift"] = table["bad_rate"] / target.mean()

    # Of all goods, how many are in this bin? The same for bads
    # Adding 0.5 avoids log(0) when a bin has no bads
    share_of_goods = (table["goods"] + 0.5) / (table["goods"] + 0.5).sum()
    share_of_bads = (table["bads"] + 0.5) / (table["bads"] + 0.5).sum()

    table["woe"] = np.log(share_of_goods / share_of_bads)
    table["iv"] = (share_of_goods - share_of_bads) * table["woe"]

    return sort_bins(table)


def sort_bins(table):
    """Numeric bins from low to high, text groups from riskiest to safest, Missing last."""
    position = []
    for name in table.index:
        number = name.split(".")[0]
        if name == "Missing":
            position.append(1000)                            # always last
        elif number.isdigit() and ". " in name:
            position.append(int(number))                     # "2. 30 to 45" -> 2
        else:
            position.append(-table.loc[name, "bad_rate"])    # minus: the highest bad rate comes first

    order = np.argsort(position, kind="stable")
    return table.iloc[order].rename_axis("bin").reset_index()


# ---------- Step 4: check if the mix of customers changed ----------

def bin_shares(values, bins):
    """Share of customers in each bin."""
    return apply_bins(values, bins).value_counts(normalize=True)


def psi(expected, actual, floor=0.0001):
    """Compare two mixes of customers. 0 = same mix, above 0.25 = big change."""
    # Line up the bins. A bin that exists on one side only gets 0 on the other side
    expected, actual = expected.align(actual, fill_value=0)

    # Replace 0 with a very small number, because log(0) does not exist
    expected = expected.clip(lower=floor)
    actual = actual.clip(lower=floor)

    change_per_bin = (actual - expected) * np.log(actual / expected)
    return change_per_bin.sum()
