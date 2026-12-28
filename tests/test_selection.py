import numpy as np
import pandas as pd
import pytest

from ascore.selection import apply_bins, bin_shares, fit_bins, psi, woe_table


def test_numeric_bins_have_similar_size():
    s = pd.Series(range(1000))
    shares = bin_shares(s, fit_bins(s))
    assert len(shares) == 10
    assert np.allclose(shares, 0.10)


def test_bins_below_one_percent_are_not_made():
    flag = pd.Series([0] * 995 + [1] * 5)              # only 0.5% have the value 1
    assert fit_bins(flag) == [-np.inf, np.inf]
    group = pd.Series(["A"] * 995 + ["B"] * 5)
    assert fit_bins(group) == ["A"]


def test_new_data_always_gets_a_bin():
    # Lower and higher than anything seen in train, and missing
    out = apply_bins(pd.Series([-999.0, 999.0, np.nan]), [-np.inf, 10, np.inf])
    assert out.tolist() == ["1. <= 10", "2. > 10", "Missing"]
    # A group never seen in train
    out = apply_bins(pd.Series(["A", "new", None]), ["A"])
    assert out.tolist() == ["A", "Other (rare groups)", "Missing"]


def test_woe_and_iv_match_a_hand_calculation():
    # Safe: 90 goods, 10 bads. Risky: 50 goods, 50 bads
    binned = pd.Series(["Safe"] * 100 + ["Risky"] * 100)
    y = pd.Series([0] * 90 + [1] * 10 + [0] * 50 + [1] * 50)
    t = woe_table(binned, y).set_index("bin")
    assert t.loc["Safe", "bad_rate"] == pytest.approx(0.10)
    assert t.loc["Safe", "woe"] == pytest.approx(1.316, abs=0.001)      # above 0 = safer
    assert t.loc["Risky", "woe"] == pytest.approx(-0.838, abs=0.001)    # below 0 = riskier
    assert t["iv"].sum() == pytest.approx(1.012, abs=0.001)


def test_bin_without_bads_has_a_finite_woe():
    t = woe_table(pd.Series(["A"] * 50 + ["B"] * 50), pd.Series([0] * 50 + [0, 1] * 25))
    assert np.isfinite(t["woe"]).all()


def test_psi_matches_a_hand_calculation():
    before, after = pd.Series({"A": 0.5, "B": 0.5}), pd.Series({"A": 0.4, "B": 0.6})
    assert psi(before, before) == 0
    assert psi(before, after) == pytest.approx(0.0405, abs=0.0001)


def test_psi_sees_a_shift_and_an_empty_bin():
    s = pd.Series(range(1000))
    bins = fit_bins(s)
    shifted = psi(bin_shares(s, bins), bin_shares(s + 500, bins))    # the lowest bins become empty
    assert np.isfinite(shifted) and shifted > 0.25
