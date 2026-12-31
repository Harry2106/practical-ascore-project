"""Measure how good a model is.

In every function
    bad        what really happened: 1 = bad customer, 0 = good customer
    pd_score   what the model predicts: a PD between 0 and 1
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


# ---------- Ranking: does the model put bad customers above good customers? ----------

def gini(bad, pd_score):
    """0 = random ranking, 1 = perfect ranking."""
    return 2 * roc_auc_score(bad, pd_score) - 1


def ks(bad, pd_score):
    """Biggest gap between the share of bads caught and the share of goods caught."""
    goods_caught, bads_caught, _ = roc_curve(bad, pd_score)
    return (bads_caught - goods_caught).max()


def gain_table(bad, pd_score):
    """Cut customers into 10 equal groups. Group 1 = riskiest 10%, group 10 = safest 10%."""
    # Step 1: sort from riskiest to safest, then number the groups 1 to 10
    customers = pd.DataFrame({"bad": bad, "pd": pd_score})
    customers = customers.sort_values("pd", ascending=False, kind="stable")
    position = np.arange(len(customers))    # 0, 1, 2, ...
    customers["group"] = position * 10 // len(customers) + 1

    # Step 2: count customers and bads in each group
    table = customers.groupby("group").agg(
        customers=("bad", "size"),
        bads=("bad", "sum"),
        average_pd=("pd", "mean"),
    )
    goods = table["customers"] - table["bads"]
    table["bad_rate"] = table["bads"] / table["customers"]
    table["lift"] = table["bad_rate"] / bad.mean()

    # Step 3: running totals, from the riskiest group down
    table["bads_caught"] = table["bads"].cumsum() / table["bads"].sum()
    table["goods_lost"] = goods.cumsum() / goods.sum()
    return table


# ---------- Size: is the PD at the right level? ----------

def observed_expected(bad, pd_score, z=1.96):
    """Real bads / expected bads. 1 = correct, above 1 = PD too low, below 1 = PD too high.

    Returns the ratio, and the lowest and highest ratio that luck alone can explain.
    z = 1.96 gives a 95% range, z = 2.58 gives a 99% range.
    """
    expected_bads = pd_score.sum()    # adding up all PDs gives the number of bads we expect
    luck = z * np.sqrt((pd_score * (1 - pd_score)).sum())

    ratio = bad.sum() / expected_bads
    lowest = (expected_bads - luck) / expected_bads
    highest = (expected_bads + luck) / expected_bads
    return ratio, lowest, highest


# ---------- Risk of customer groups ----------

def bad_rate_by_group(groups, bad):
    """One row per group: customers, bads, bad rate and lift. Lift 2 = twice as risky as average."""
    table = bad.groupby(groups, observed=True).agg(customers="size", bads="sum")
    table["share"] = table["customers"] / len(bad)
    table["bad_rate"] = table["bads"] / table["customers"]
    table["lift"] = table["bad_rate"] / bad.mean()
    return table
