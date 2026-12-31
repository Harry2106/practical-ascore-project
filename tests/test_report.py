import matplotlib

matplotlib.use("Agg")    # draw without opening a window

import matplotlib.pyplot as plt
import pandas as pd

from ascore import report


def test_table_formats(monkeypatch):
    shown = []
    monkeypatch.setattr(report, "display", shown.append)
    table = pd.DataFrame({"group": ["A"], "customers": [61503], "bad_rate": [0.0807], "gini": [0.55512]})
    report.show_table(table, percent=["bad_rate"], whole=["customers"])
    html = shown[0].to_html()
    for text in ["A", "61,503", "8.07%", "0.555"]:
        assert text in html


def test_bars_have_one_label_each_and_small_groups_are_grey():
    fig, ax = plt.subplots()
    report.draw_bars(ax, pd.Series({"Big": 0.081, "Small": 0.4}), "Bad rate", percent=True, average=0.08, grey=["Small"])
    labels = [text.get_text() for text in ax.texts]
    assert labels == ["8.1%", "40.0%"]
    assert matplotlib.colors.to_hex(ax.patches[1].get_facecolor()) == report.GREY
    plt.close(fig)
