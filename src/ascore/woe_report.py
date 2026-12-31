"""Write one HTML page with the bins, WOE and IV of every feature.

The page is for reading only: no other step uses it. Open reports/woe_iv_report.html in a browser.
"""
from ascore.config import ROOT

COLUMNS = ["bin", "customers", "share", "goods", "bads", "bad_rate", "lift", "woe", "iv"]
FORMATS = {
    "customers": "{:,}", "goods": "{:,}", "bads": "{:,}", "share": "{:.1%}", "bad_rate": "{:.2%}",
    "lift": "{:.2f}", "woe": "{:+.3f}", "iv": "{:.4f}",
}

PAGE_START = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>WOE and IV report</title>
<style>
body { font: 14px/1.5 system-ui, sans-serif; color: #222; background: #fff; max-width: 1050px; margin: 32px auto; padding: 0 16px; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { padding: 4px 12px; border-bottom: 1px solid #e5e5e5; text-align: right; }
th { background: #f5f5f5; }
td.col0, th.col0, .dataframe td:nth-child(2), .dataframe th:nth-child(2) { text-align: left; }
td.col7 { min-width: 150px; }
h2 { font-size: 17px; margin: 36px 0 0; }
p { margin: 4px 0 8px; }
</style></head><body id="top">
<h1>WOE and IV report</h1>
"""

GUIDE = """<p>WOE = ln(share of goods / share of bads). Blue, above 0: safer than average. Red, below 0: riskier.
Gini is measured on the WOE of each feature.</p>
<p>IV guide: below 0.02 very weak, 0.02 to 0.1 weak, 0.1 to 0.3 medium, 0.3 to 0.5 strong, 0.5 or more check for leakage.</p>
"""


def save_woe_report(iv, woe_tables, target):
    """Write the page: the ranking of all features first, then the bins of each feature.

    iv           one row per feature, sorted by IV, index = rank
    woe_tables   dictionary: feature -> its table from woe_table()
    """
    # The same colour scale for all features, so they can be compared
    largest_woe = 0
    for table in woe_tables.values():
        largest_woe = max(largest_woe, table["woe"].abs().max())

    summary = (f"<p>{len(iv)} features, sorted by IV. Train only: {len(target):,} customers, "
               f"bad rate {target.mean():.2%}.</p>\n")

    sections = ""
    for rank, row in iv.iterrows():
        sections += feature_section(rank, row, woe_tables[row["feature"]], largest_woe)

    page = PAGE_START + summary + GUIDE + ranking_table(iv) + "\n" + sections + "\n</body></html>"
    path = ROOT / "reports" / "woe_iv_report.html"
    path.write_text(page, encoding="utf-8")
    return path


def ranking_table(iv):
    """The first table of the page. Each feature name is a link to its bins."""
    links = []
    for feature in iv["feature"]:
        links.append(f'<a href="#{feature}">{feature}</a>')

    ranking = iv.copy()
    ranking["feature"] = links
    ranking = ranking.rename_axis("rank").reset_index()
    formatters = {"missing": "{:.1%}".format, "iv": "{:.3f}".format, "gini": "{:.3f}".format}
    return ranking.to_html(index=False, escape=False, border=0, formatters=formatters)


def feature_section(rank, row, woe_table, largest_woe):
    """The title and the bins of one feature. Blue bar = safer, red bar = riskier."""
    title = f'<h2 id="{row["feature"]}">{rank}. {row["feature"]}</h2>'
    subtitle = (f'<p>{row["pillar"]} | IV {row["iv"]:.3f} ({row["strength"]}) | Gini {row["gini"]:.3f} | '
                f'<a href="#top">Back to ranking</a></p>')

    styled = woe_table[COLUMNS].style.hide(axis="index")
    styled = styled.format(FORMATS).format(escape="html", subset=["bin"])
    styled = styled.bar(subset=["woe"], align="zero", vmin=-largest_woe, vmax=largest_woe, color=["#f2b5b4", "#b3d1f2"])
    return title + subtitle + styled.to_html(table_uuid=f"t{rank}")
