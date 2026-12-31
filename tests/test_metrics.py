import numpy as np
import pandas as pd
import pytest

from ascore.metrics import bad_rate_by_group, gain_table, gini, ks, observed_expected


def test_gini_and_ks_of_a_perfect_and_a_reversed_ranking():
    bad = pd.Series([0, 0, 1, 1])
    assert gini(bad, pd.Series([0.1, 0.2, 0.8, 0.9])) == 1
    assert ks(bad, pd.Series([0.1, 0.2, 0.8, 0.9])) == 1
    assert gini(bad, pd.Series([0.9, 0.8, 0.2, 0.1])) == -1


def test_gain_table_starts_with_the_riskiest_customers():
    # 100 customers, 10 bads, and the model puts all bads on top
    pd_score = pd.Series(np.linspace(0.99, 0.01, 100))
    bad = pd.Series([1] * 10 + [0] * 90)
    table = gain_table(bad, pd_score)
    assert table["customers"].tolist() == [10] * 10
    assert table.loc[1, "bad_rate"] == 1
    assert table.loc[1, "lift"] == pytest.approx(10)       # 100% bad / 10% average
    assert table.loc[1, "bads_caught"] == 1
    assert table.loc[1, "goods_lost"] == 0
    assert table.loc[10, "goods_lost"] == 1


def test_observed_expected_matches_a_hand_calculation():
    # 100 customers with a PD of 10%: 10 bads expected, 15 happened
    bad = pd.Series([1] * 15 + [0] * 85)
    ratio, lowest, highest = observed_expected(bad, pd.Series([0.10] * 100), z=2)
    assert ratio == pytest.approx(1.5)
    assert lowest == pytest.approx(0.4)     # luck = 2 * sqrt(100 * 0.1 * 0.9) = 6 bads
    assert highest == pytest.approx(1.6)


def test_bad_rate_by_group_matches_a_hand_calculation():
    groups = pd.Series(["A"] * 50 + ["B"] * 50)
    bad = pd.Series([1] * 5 + [0] * 45 + [1] * 15 + [0] * 35)    # A: 10% bad, B: 30% bad, average: 20%
    table = bad_rate_by_group(groups, bad)
    assert table["bad_rate"].tolist() == [0.1, 0.3]
    assert table["lift"].tolist() == pytest.approx([0.5, 1.5])
    assert table["share"].tolist() == [0.5, 0.5]
