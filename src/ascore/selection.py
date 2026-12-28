"""Bins, WOE, IV and PSI, to choose features and to encode them.

    bins = fit_bins(train["AGE"])                    learn the bins on train only
    binned = apply_bins(valid["AGE"], bins)          use the same bins on any data
    woe_table(apply_bins(train["AGE"], bins), y)     bad rate, WOE and IV of each bin
    psi(bin_shares(train["AGE"], bins), bin_shares(valid["AGE"], bins))
"""
import numpy as np
import pandas as pd

MAX_BINS = 10       # numeric: at most 10 groups of similar size
MIN_SHARE = 0.01    # a bin needs at least 1% of customers


def fit_bins(s):
    """Learn the bins of one feature: cut points (numeric) or groups to keep (categorical)."""
    if not pd.api.types.is_numeric_dtype(s):
        share = s.value_counts(normalize=True)
        return share[share >= MIN_SHARE].index.tolist()
    x = s.dropna()
    # Few values: one bin per value. Many values: cut at the deciles
    cuts = np.sort(x.unique()) if x.nunique() <= MAX_BINS else np.unique(x.quantile(np.arange(1, MAX_BINS) / MAX_BINS))
    edges, last = [-np.inf], 0.0
    for c in cuts:
        below = (x <= c).mean()
        if below - last >= MIN_SHARE and 1 - below >= MIN_SHARE:    # skip a cut that makes a tiny bin
            edges.append(c)
            last = below
    return edges + [np.inf]


def apply_bins(s, bins):
    """Put each customer in a bin. Missing gets its own bin."""
    if pd.api.types.is_numeric_dtype(s):
        labels = [f"<= {b:,.4g}" if a == -np.inf else f"> {a:,.4g}" if b == np.inf else f"{a:,.4g} to {b:,.4g}"
                  for a, b in zip(bins[:-1], bins[1:])]
        labels = [f"{i}. {t}" for i, t in enumerate(labels, 1)]    # number keeps labels unique and in order
        out = pd.cut(s, bins, labels=labels).astype(object)
    else:
        out = s.astype(object).where(s.isin(bins) | s.isna(), "Other (rare groups)")
    return out.where(s.notna(), "Missing")


def woe_table(binned, y):
    """Bad rate, WOE and IV of each bin. WOE above 0 = safer than average."""
    t = y.groupby(binned).agg(customers="size", bads="sum")
    t["goods"] = t["customers"] - t["bads"]
    t["share"] = t["customers"] / len(y)
    t["bad_rate"] = t["bads"] / t["customers"]
    t["lift"] = t["bad_rate"] / y.mean()
    good = (t["goods"] + 0.5) / (t["goods"] + 0.5).sum()    # + 0.5 avoids log(0) in a bin without bads
    bad = (t["bads"] + 0.5) / (t["bads"] + 0.5).sum()
    t["woe"] = np.log(good / bad)
    t["iv"] = (good - bad) * t["woe"]
    # Numeric bins in order, categorical groups from riskiest to safest, Missing last
    order = sorted(t.index, key=lambda b: (b == "Missing", int(b.split(".")[0]) if b[0].isdigit() and ". " in b else 0, -t.loc[b, "bad_rate"]))
    return t.loc[order].rename_axis("bin").reset_index()


def bin_shares(s, bins):
    """Share of customers in each bin."""
    return apply_bins(s, bins).value_counts(normalize=True)


def psi(expected, actual, floor=0.0001):
    """Compare two mixes of customers. 0 = same mix, higher = bigger change."""
    e, a = expected.align(actual, fill_value=0)      # a bin can be empty on one side
    e, a = e.clip(lower=floor), a.clip(lower=floor)    # avoids log(0)
    return ((a - e) * np.log(a / e)).sum()
