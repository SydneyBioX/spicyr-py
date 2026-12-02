"""Survival results carry each patient's CR2 contribution to every pair's score coefficient (unit_influence, as
spicyR 2.1.2's unitInfluence): the core's influences, rows and columns, squares summing to score_se^2, and
test_correlation() as their cross-products (mirrors spicyR's tests/testthat/test-survival.R)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import spicyr
from spicyr import _core

HERE = Path(__file__).parent / "shared_cases"
CELLS = pd.read_csv(HERE / "cells.csv")
PATIENTS = sorted(CELLS["patient"].unique())
SURV = ("time", "event")


def fit(cells=CELLS, survival=SURV, **kw):
    kw.setdefault("subject", "patient")
    kw.setdefault("r", 30)
    return spicyr.spicy(cells, survival=survival, **kw)


def norms(res):
    tab = res.cell_results
    tested = tab["p_value"].notna().to_numpy()
    P = res.unit_influence.loc[tab.index].to_numpy(float)
    return tab, tested, P


def test_the_core_returns_the_influences():
    """survival_test returns one influence per unit, squares summing to score_se^2; none when not tested."""
    rows = {
        "img": np.arange(6, dtype=np.int32),
        "O": np.array([1.2, -0.4, 0.9, 0.1, -1.1, 0.5]),
        "E": np.zeros(6),
        "n": np.ones(6),
        "v": np.array([0.5, 0.7, 0.4, 0.9, 0.6, 0.8]),
    }
    unit = np.arange(6, dtype=np.int32)
    time = np.array([2.0, 5.0, 1.0, 7.0, 3.0, 4.0])
    event = np.array([1, 0, 1, 0, 1, 1], dtype=np.int32)
    M = _core.cox_fit(time, event, np.zeros(0), 0)["martingale"]
    z = _core.survival_test(rows, unit, 6, M, time, event, np.zeros(0), 0, np.zeros(0), 0)
    assert z["ok"]
    assert len(z["influence"]) == 6
    np.testing.assert_allclose(np.sqrt(np.sum(np.asarray(z["influence"]) ** 2)), z["score_se"], rtol=1e-10)
    z0 = _core.survival_test(rows, unit, 6, M, time, np.zeros(6, dtype=np.int32), np.zeros(0), 0, np.zeros(0), 0)
    assert not z0["ok"] and len(z0["influence"]) == 0


@pytest.mark.parametrize("effect", ["fraction", "count"])
@pytest.mark.parametrize("adjust", [False, True])
@pytest.mark.parametrize("covariates", [None, "age", "img_cells"])
def test_unit_influence_rows_columns_and_norms(effect, adjust, covariates):
    """One row per pair, one column per patient; untested rows NaN; norms are score_se; no outcome gives 0."""
    gone = ["A03", "B02", "B06"]  # time_na is missing for these patients
    res = fit(
        survival=("time_na", "event"),
        from_=["tumour", "T"],
        effect=effect,
        adjust_abundance=adjust,
        covariates=covariates,
    )
    tab, tested, P = norms(res)
    assert list(res.unit_influence.index) == list(tab.index)
    assert sorted(res.unit_influence.columns) == PATIENTS
    assert tested.any()
    assert np.isnan(P[~tested]).all()
    assert np.isfinite(P[tested]).all()
    np.testing.assert_allclose(np.sqrt((P[tested] ** 2).sum(axis=1)), tab["score_se"].to_numpy()[tested], rtol=1e-10)
    assert (res.unit_influence.loc[tab.index[tested], gone].to_numpy() == 0).all()


def test_cell_weights_self_and_nested_pairs():
    """Self and nested pairs of labels are tested, with their influences; a pair of disjoint labels is the pair of
    cell types."""
    M = pd.get_dummies(CELLS["cellType"]).astype(float)
    M["lymph"] = CELLS["cellType"].isin(["T", "B"]).astype(float)
    res = fit(cell_weights=M, from_=["T", "lymph", "tumour"], to=["T", "lymph", "tumour"])
    tab, tested, P = norms(res)
    assert len(tab) == 9
    for k in ["T__T", "lymph__lymph", "T__lymph", "lymph__T", "tumour__lymph"]:
        assert np.isfinite(tab.loc[k, "p_value"]), k
    np.testing.assert_allclose(np.sqrt((P[tested] ** 2).sum(axis=1)), tab["score_se"].to_numpy()[tested], rtol=1e-10)
    ct = fit(from_="tumour", to="T")
    np.testing.assert_allclose(
        res.unit_influence.loc["tumour__T"].to_numpy(float),
        ct.unit_influence.loc["tumour__T", res.unit_influence.columns].to_numpy(float),
        rtol=1e-10,
        atol=1e-14,
    )


def test_columns_belong_to_their_patients():
    """Reversing the cells' order permutes nothing: each column stays with its patient."""
    a = fit(from_="T", to="tumour")
    b = fit(cells=CELLS.iloc[::-1].reset_index(drop=True), from_="T", to="tumour")
    np.testing.assert_allclose(
        a.unit_influence[PATIENTS].to_numpy(float), b.unit_influence[PATIENTS].to_numpy(float), rtol=1e-10, atol=1e-14
    )


def test_k_neighbours_and_no_subject():
    """k nearest neighbours; without a subject every image is a unit (one column per image)."""
    for res in (fit(k=8, r=None, from_="T"), fit(subject=None, from_="T", to="tumour")):
        tab, tested, P = norms(res)
        assert tested.any()
        np.testing.assert_allclose(
            np.sqrt((P[tested] ** 2).sum(axis=1)), tab["score_se"].to_numpy()[tested], rtol=1e-10
        )
    ns = fit(subject=None, from_="T", to="tumour")
    assert sorted(ns.unit_influence.columns) == sorted(CELLS["imageID"].unique())


def test_test_correlation_of_a_survival_result():
    """The cross-products of the patients' contributions, divided by the standard errors; cr2 only; checked."""
    res = fit(from_=["tumour", "T"])
    R = res.test_correlation()
    tab, tested, P = norms(res)
    assert list(R.index) == list(tab.index) and list(R.columns) == list(tab.index)
    Rv = R.to_numpy()
    np.testing.assert_allclose(Rv, Rv.T, equal_nan=True)
    np.testing.assert_allclose(np.diag(Rv)[tested], 1.0)
    U = P[tested] / np.sqrt((P[tested] ** 2).sum(axis=1))[:, None]
    np.testing.assert_allclose(Rv[np.ix_(tested, tested)], U @ U.T, rtol=1e-12, atol=1e-14)
    assert np.isnan(Rv[~tested]).all()
    with pytest.raises(ValueError, match="cr2"):
        res.test_correlation("permutation")
    bad = fit(from_=["tumour", "T"])
    k = tab.index[tested][0]
    bad.unit_influence.loc[k] *= 2
    with pytest.raises(ValueError, match="standard errors"):
        bad.test_correlation()
    old = fit(from_="T", adjust_abundance=True)
    assert isinstance(old.test_correlation(), pd.DataFrame)
    old.unit_influence = None  # a result from before 1.99.48
    with pytest.raises(ValueError, match="1.99.48"):
        old.test_correlation()


def test_condition_results_have_no_unit_influence():
    res = spicyr.spicy(CELLS, condition="condition", subject="patient", r=30, from_="tumour", to="T")
    assert res.unit_influence is None
