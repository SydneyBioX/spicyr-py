"""signif_plot(): the order of the cell types and the limit on the bubble sizes (mirrors spicyR's test-signifPlot.R)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import spicyr

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

CELLS = pd.read_csv(Path(__file__).parent / "shared_cases" / "cells.csv")
TYPES = sorted(CELLS["cellType"].unique())


@pytest.fixture(scope="module")
def res():
    return spicyr.spicy(CELLS, condition="condition", subject="patient", r=30)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


def ticks(ax):
    return [t.get_text() for t in ax.get_xticklabels()], [t.get_text() for t in ax.get_yticklabels()]


def discs(ax):
    """The radius of every bubble and the pairs with a ring, by the labels at their positions."""
    from matplotlib.patches import Circle, Wedge

    xs, ys = ticks(ax)
    radius = {(ys[round(p.center[1])], xs[round(p.center[0])]): p.r for p in ax.patches if isinstance(p, Wedge)}
    ring = {(ys[round(p.center[1])], xs[round(p.center[0])]) for p in ax.patches if isinstance(p, Circle)}
    return radius, ring


def size_labels(ax):
    return [t.get_text() for t in ax.figure.legends[0].get_texts()]


def test_marks_to_plot_sets_the_order(res):
    tab = res.cell_results
    cutoff = np.sort(tab["p_value"])[3] * 1.0001  # four pairs with a ring, whatever the data
    want = {(f, t) for f, t, p in zip(tab["from"], tab["to"], tab["p_value"], strict=True) if p < cutoff}
    ax = res.signif_plot(cutoff=cutoff)
    assert ticks(ax) == (TYPES, TYPES)
    assert discs(ax)[1] == want
    order = [*TYPES[::-1][2:], *TYPES[::-1][:2]]
    bx = res.signif_plot(cutoff=cutoff, marks_to_plot=order)
    assert ticks(bx) == (order, order[::-1])  # the first at the left and at the top
    assert discs(bx) == discs(ax)
    assert ticks(res.signif_plot(marks_to_plot=order[:2])) == (order[:2], order[:2][::-1])


def test_min_p_limits_the_sizes_only(res):
    from copy import deepcopy

    few = deepcopy(res)
    few.cell_results.iloc[0, few.cell_results.columns.get_loc("p_value")] = 1e-30
    a, b = few.signif_plot(), few.signif_plot(min_p=0.001)
    ra, rb = discs(a)[0], discs(b)[0]
    p = few.cell_results.set_index(["from", "to"])["p_value"]
    for k, r in rb.items():
        assert r >= ra[k]
        np.testing.assert_allclose(r, max(-np.log10(max(p[k], 0.001)) / 3 / 2, 0.15))
    assert discs(a)[1] == discs(b)[1]
    assert size_labels(b)[-1] == "3 or more"
    assert "more" not in " ".join(size_labels(a))
    few.cell_results.iloc[0, few.cell_results.columns.get_loc("p_value")] = 0.0  # a p-value of 0 can be drawn
    assert np.isclose(max(discs(few.signif_plot(fdr=True, min_p=0.01))[0].values()), 0.5)
    # no p-value below it: as without it
    assert discs(res.signif_plot(min_p=1e-300)) == discs(res.signif_plot())
    for bad in (-1, 1, np.nan, [0.1, 0.2], "a", None, True):
        with pytest.raises(ValueError, match="min_p"):
            res.signif_plot(min_p=bad)


def test_survival():
    s = spicyr.spicy(CELLS, survival=("time", "event"), subject="patient", r=30)
    ax = s.signif_plot(marks_to_plot=TYPES[::-1], min_p=0.5)
    assert ticks(ax) == (TYPES[::-1], TYPES)
    assert size_labels(ax)[-1] == "0.3 or more"
