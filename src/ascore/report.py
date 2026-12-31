"""Show tables and charts in the same simple style in every notebook.

Example
    show_table(table, percent=["bad_rate"], whole=["customers"])
    fig, ax = plt.subplots()
    draw_bars(ax, table["bad_rate"], "Bad rate by age", percent=True)
"""
import pandas as pd
from IPython.display import display

BLUE = "#2a78d6"
ORANGE = "#eb6834"
GREY = "#b5b4ae"


def show_table(table, percent=(), whole=(), decimals=3, title=""):
    """Show a table with readable numbers.

    percent    columns to show as 8.07%
    whole      columns to show as 61,503
    decimals   number of decimals in all other number columns
    """
    formats = {}
    for column in table.columns:
        if column in percent:
            formats[column] = "{:.2%}"
        elif column in whole:
            formats[column] = "{:,.0f}"
        elif pd.api.types.is_numeric_dtype(table[column]):
            formats[column] = "{:,." + str(decimals) + "f}"

    display(table.style.format(formats, na_rep="-", escape="html").set_caption(title))


def draw_bars(ax, values, title, percent=False, decimals=1, average=None, grey=()):
    """Draw one horizontal bar per row of `values`, with the number next to it.

    ax        where to draw, from plt.subplots()
    percent   True shows 0.081 as 8.1%
    average   draws a dashed line, to compare each bar with the portfolio
    grey      names of bars to draw in grey, for example groups that are too small
    """
    names = []
    colors = []
    labels = []
    for name, value in values.items():
        names.append(str(name))
        colors.append(GREY if name in grey else BLUE)
        labels.append(f"{value:.{decimals}%}" if percent else f"{value:,.{decimals}f}")

    bars = ax.barh(names, values, color=colors, height=0.65)
    white_box = {"facecolor": "white", "edgecolor": "none", "pad": 1}    # keeps the number readable on a line
    ax.bar_label(bars, labels=labels, padding=4, bbox=white_box)
    if average is not None:
        ax.axvline(average, color="black", linestyle="--", linewidth=1, zorder=0)

    ax.invert_yaxis()             # first row on top
    ax.margins(x=0.15)            # space for the labels
    ax.set_title(title, loc="left")
    ax.xaxis.set_visible(False)   # the labels already show the numbers
    remove_borders(ax)


def remove_borders(ax):
    """Remove the top and right lines of a chart, so it is easier to read."""
    ax.spines[["top", "right"]].set_visible(False)
