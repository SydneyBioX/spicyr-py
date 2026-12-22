"""Each patient's CR2 contribution to every test (unit_influence) for adjusted tests, a continuous condition and more than
two conditions: its rows and norms, test_correlation(), and the messages about covariates and subjects (mirrors
spicyR's tests/testthat/test-influence.R; the values are checked against spicyR in test_correlation.py)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import spicyr

CELLS = pd.read_csv(Path(__file__).parent / "shared_cases" / "cells.csv")


def fit(cells=CELLS, condition="condition", **kw):
    kw.setdefault("r", 30)
    kw.setdefault("from_", ["tumour", "T"])
    return spicyr.spicy(cells, condition=condition, subject="patient", **kw)


def check(res):
    tab = res.cell_results
    tested = tab["p_value"].notna().to_numpy()
    P = res.unit_influence.to_numpy(float)
    assert tested.any()
    assert list(res.unit_influence.index) == list(tab.index)
    assert np.isnan(P[~tested]).all() and np.isfinite(P[tested]).all()
    np.testing.assert_allclose(np.sqrt((P[tested] ** 2).sum(axis=1)), tab["se"].to_numpy()[tested], rtol=1e-10)
    R = res.test_correlation().to_numpy()
    U = P[tested] / np.sqrt((P[tested] ** 2).sum(axis=1))[:, None]
    np.testing.assert_allclose(R[np.ix_(tested, tested)], U @ U.T, rtol=0, atol=1e-12)
    assert np.isnan(R[~tested]).all()


@pytest.mark.parametrize("effect", ["fraction", "count"])
@pytest.mark.parametrize("covariates", ["age", "img_cells", ["age", "batch"]])
@pytest.mark.parametrize("adjust", [False, True])
def test_adjusted(effect, covariates, adjust):
    check(fit(effect=effect, covariates=covariates, adjust_abundance=adjust))


@pytest.mark.parametrize("condition", ["age", "stage"])
@pytest.mark.parametrize("covariates", [None, "batch"])
def test_continuous_and_levels(condition, covariates):
    check(fit(condition=condition, covariates=covariates))


def test_a_missing_covariate_leaves_the_patient_out():
    res = fit(covariates="age_na")
    check(res)
    tested = res.cell_results["p_value"].notna().to_numpy()
    assert (res.unit_influence.loc[tested, ["A02", "B05"]].to_numpy() == 0).all()


def test_none_for_the_unadjusted_test_and_several_radii():
    assert fit().unit_influence is None
    several = fit(r=[20, 30], covariates="age")
    assert several.unit_influence is None
    with pytest.raises(ValueError, match="one radius"):
        several.test_correlation()


def test_a_covariate_confounded_with_the_condition_keeps_the_unadjusted_test():
    d = CELLS.assign(site=np.where(CELLS["condition"] == "A", "s1", "s2"))
    res = fit(d, covariates="site")
    check(res)
    assert res.cell_results["adjusted_for"].str.startswith("none").all()
    np.testing.assert_allclose(res.cell_results["se"], fit().cell_results["se"], equal_nan=True)


def test_covariate_levels():
    """An unused category changes nothing; a covariate with one value is refused by name."""
    site = np.where(CELLS["patient"].str[-1].astype(int) % 2, "s1", "s2")
    a = fit(CELLS.assign(site=pd.Categorical(site, ["s1", "s2"])), covariates="site")
    b = fit(CELLS.assign(site=pd.Categorical(site, ["s1", "unused", "s2"])), covariates="site")
    assert (a.cell_results["adjusted_for"] == "covariates").any()
    pd.testing.assert_frame_equal(a.cell_results, b.cell_results)
    for value in ("b1", 3.0):
        with pytest.raises(ValueError, match="single value.*batch"):
            fit(CELLS.assign(batch=value), covariates="batch")


def test_a_covariate_named_as_a_coordinate_is_used():
    """An AnnData covariate called x is not replaced by the coordinates of obsm["spatial"]."""
    ad = pytest.importorskip("anndata")
    obs = CELLS.drop(columns=["x", "y"]).set_axis(CELLS.index.astype(str))
    a = ad.AnnData(np.zeros((len(obs), 1)), obs=obs.assign(x=obs["age"]))
    a.obsm["spatial"] = CELLS[["x", "y"]].to_numpy()
    np.testing.assert_array_equal(
        fit(a, covariates="x").cell_results["p_value"], fit(a, covariates="age").cell_results["p_value"]
    )


def test_a_subject_with_samples_of_two_conditions_is_refused_with_what_to_do():
    visit = CELLS["imageID"].str.endswith("_1")
    with pytest.raises(ValueError, match="single 'visit' level.*not independent"):
        fit(CELLS.assign(visit=np.where(visit, "pre", "post")), condition="visit")
    with pytest.raises(ValueError, match="single value of 'day'.*not independent"):
        fit(CELLS.assign(day=visit * 7 + CELLS["age"]), condition="day")
