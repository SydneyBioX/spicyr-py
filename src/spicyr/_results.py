"""The results of ``spicy()``, with the accessors of spicyR's ``SpicyResults`` (topPairs, bind, the plots)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ._cell import p_adjust_bh
from ._coltest import _signif, _signif1

# the main columns of top_pairs(), in the order of the table; each covariate's effect and p-value follow
_MAIN_COLUMNS = [
    "from",
    "to",
    "parent",
    "level",
    "r",
    "excess_ref",
    "excess_comp",
    "excess_difference",
    "excess_mean",
    "excess_slope",
    "hazard_ratio_sd",
    "p_value",
    "p_adj",
    "overall_p_value",
    "overall_p_adj",
]
# top_pairs(n=): 10, or with a cutoff every pair below it
_ALL_BELOW_CUTOFF = object()


def _from_alias(from_, kwargs):
    """``from`` as a keyword (``**{"from": ...}``) for ``from_``; any other keyword is an error."""
    if "from" in kwargs:
        from_ = kwargs.pop("from")
    if kwargs:
        raise TypeError(f"unexpected arguments: {list(kwargs)}")
    return from_


def _pick_pairs(tab, from_, to):
    """The rows of the chosen ``from`` and ``to`` cell types; an error names a type with no pair."""
    for side, want in (("from", from_), ("to", to)):
        if want is None:
            continue
        want = [want] if isinstance(want, str) else list(want)
        have = set(tab[side].astype(str))
        miss = [w for w in want if w not in have]
        if miss:
            raise ValueError(f"no pair with {side} = {', '.join(repr(m) for m in miss)} in the results.")
        tab = tab[tab[side].astype(str).isin(want)]
    return tab


# matplotlib's tab10, translucent, for the plotly boxes (the same colours as the static plot)
_TAB10_RGBA = [
    "rgba(31,119,180,0.3)",
    "rgba(255,127,14,0.3)",
    "rgba(44,160,44,0.3)",
    "rgba(214,39,40,0.3)",
    "rgba(148,103,189,0.3)",
    "rgba(140,86,75,0.3)",
]


@dataclass
class SpicyResults:
    """Results of :func:`spicyr.spicy`.

    ``cell_results`` is the full table, one row per pair (and per level when there are more than two
    conditions): for the extra fraction the pair's ``side`` ("attract" or "avoid", which sets its scale), the effect
    (``effect``: "fraction", the extra fraction of ``to`` cells moved next to or away from ``from`` cells within ``r``,
    or "count", the extra ``from`` cells per ``to`` cell) in the reference condition (``excess_ref``) and the
    comparison condition, the
    difference, its standard error, Satterthwaite df, p-value and BH-adjusted p-value, the frailty variance
    ``tau2``, what the test was adjusted for (``adjusted_for``), the effect and p-value of each adjustment
    (``abundance_effect``, ``<covariate>_effect``, ...) and the unadjusted test (``unadjusted_*``).
    ``image_weights`` gives, for every pair, each image's share of its condition's information, and with two
    conditions ``condition_information`` gives that information for each pair (pairs x conditions: the sum of the
    patients' weights; see :meth:`test_correlation`). With adjustment or several radii, ``pairwise_assoc``,
    ``image_weights`` and ``condition_information`` are those of the unadjusted test at the radius nearest the
    median. For survival: the score test
    (``score_coefficient``, ``p_value``) and the hazard ratio per SD of the shrunken excess.

    ``unit_influence`` (a survival outcome, a continuous condition, more than two conditions or an adjusted test, at one
    radius) has one row per row of ``cell_results`` and one column per patient (per image without ``subject``): the
    patient's CR2 contribution to the test of ``p_value`` (the score coefficient, the slope, or the difference from the
    reference). With ``variance="cr2"`` its squares sum to the square of the test's standard error (``score_se`` or
    ``se``), and the cross-products of two rows estimate the covariance of their estimates (see
    :meth:`test_correlation`). A patient with no outcome, or with no image row in a pair, contributes 0; the row of a
    pair not tested is NaN.

    With more than two conditions each pair also has its overall test (``overall_F`` on ``overall_df1`` and
    ``overall_df2`` df, ``overall_p_value``, ``overall_p_adj``: the CR2 Wald test of every level equal to the
    reference, with the HTZ small-sample F of Tipton and Pustejovsky). With a continuous condition (``continuous``),
    one row per pair: the effect at the condition's mean (``excess_mean``) and its slope per unit of the condition
    (``excess_slope``), with its CR2 standard error and Satterthwaite df; ``condition`` holds each image's value.
    ``follow_up_results`` (more than two conditions) holds the follow-up comparisons of two levels for the pairs
    called by the overall test at level ``alpha`` (see :meth:`top_follow_ups`). With several radii and
    ``combine="maxT"``, ``maxT_converged`` says whether a pair's max-T p-value met its error target (about 0.1%).
    For survival, ``log_hr_se`` is model-based and approximate, ``n_deaths`` counts the deaths among the informative
    patients, and every requested pair has a row, with ``not_tested`` giving why a pair was not tested.
    """

    cell_results: pd.DataFrame
    levels: list | None
    survival: bool
    radius_results: pd.DataFrame | None = None
    image_ids: list = field(default_factory=list)
    condition: list | None = None
    subject: list | None = None
    pairwise_assoc: dict = field(default_factory=dict)
    image_weights: dict = field(default_factory=dict)
    r: list | None = None
    k: int | None = None
    method: str = "cell"
    effect: str = "fraction"
    variance: str | None = None
    continuous: bool = False
    follow_up_results: pd.DataFrame | None = None
    alpha: float | None = None
    condition_information: pd.DataFrame | None = None
    unit_influence: pd.DataFrame | None = None

    # --- spicyR-style matrices -----------------------------------------------------------------------
    def _wide(self, col):
        t = self.cell_results
        if "level" in t.columns:
            key = t["from"] + "__" + t["to"]
            labels = list(dict.fromkeys(key))
            out = pd.DataFrame(index=labels)
            out["(Intercept)"] = (
                t["excess_ref"].groupby(key).first().reindex(labels) if col == "excess_difference" else np.nan
            )
            for l in self.levels[1:]:
                k = (t["level"] == l).to_numpy()
                out[f"condition{l}"] = pd.Series(t.loc[k, col].to_numpy(), index=key[k]).reindex(labels)
            return out
        if self.continuous:
            first = t["excess_mean"] if col == "excess_slope" else np.nan
            return pd.DataFrame({"(Intercept)": first, "condition": t[col]}, index=t.index)
        term = "condition" if self.survival else f"condition{self.levels[1]}"
        first = t["excess_ref"] if col == "excess_difference" and not self.survival else np.nan
        return pd.DataFrame({"(Intercept)": first, term: t[col]}, index=t.index)

    @property
    def coefficient(self) -> pd.DataFrame:
        return self._wide("log_hr_sd" if self.survival else "excess_slope" if self.continuous else "excess_difference")

    @property
    def p_value(self) -> pd.DataFrame:
        return self._wide("p_value")

    @property
    def se(self) -> pd.DataFrame:
        return self._wide("score_se" if self.survival else "se")

    def test_correlation(self, method: str = "cr2", n_permutations: int = 1000, cores: int = 1) -> pd.DataFrame:
        """The correlation between the tests of the pairs.

        The tests of pairs that share a cell type, or that are nested (a cell type and a group containing it), are
        correlated through the patients they share. This estimates the correlation between every two pairs' tests from
        the one fit, for a correction for multiple testing that uses it in place of independence.

        Each pair's difference between conditions is a weighted mean over patients: a patient's summary is the
        weighted mean of its images' effects (``pairwise_assoc``) with the images' weights (``image_weights``), and its
        weight is the sum of its images' weights times its condition's information (``condition_information``).

        ``method="cr2"``: each patient's CR2 influence on the difference, psi = h (summary - its condition's mean) /
        sqrt(1 - h) with h the patient's share of its condition's weight, negated in the reference condition. Its
        squares sum to the test's squared standard error, and the cross-products of two pairs' influences, divided by
        the two standard errors, estimate the correlation of their differences. It is noisy when a few patients carry
        most of a pair's weight and one condition is small.

        ``method="permutation"``: the conditions are permuted over the patients ``n_permutations`` times; for each
        permutation every test is recomputed in closed form from the patients' summaries and weights (each condition's
        weighted mean, its CR2 variance and Satterthwaite df, as :func:`spicyr.spicy` computes them; the
        between-patient variance is held at the fit's, and of spicy()'s rules for not testing a pair only the need for
        two patients in each condition is applied), and its p-value is turned into a z with the sign of its
        (skewness-corrected) t (0 when a condition has fewer than two of the pair's patients). The correlation of the tests' z over the permutations is returned. The permutations come from a
        fixed seed, so a result always gives the same matrix, in Python and in R.

        Needs one radius (or ``k``) and ``variance="cr2"``.

        For adjusted tests (covariates or ``adjust_abundance=True``), a continuous condition, more than two conditions
        and a survival outcome, ``unit_influence`` holds each patient's CR2 contribution to the test of ``p_value`` (the
        adjusted difference, the slope, the difference of a level from the reference, or the coefficient of the
        martingale residual; see :func:`spicyr.spicy`); their cross-products, divided by the two standard errors,
        estimate the correlation of the tests (``method="cr2"`` only). With more than two conditions there is a test for
        every pair and level; the overall test of a pair is not a single difference and has no correlation here.

        Parameters
        ----------
        method
            ``"cr2"`` (the default) or ``"permutation"`` (two conditions without adjustment only).
        n_permutations
            The number of permutations for ``method="permutation"``.
        cores
            The number of threads for ``method="permutation"``.

        Returns
        -------
        A symmetric DataFrame with one row and one column per row of ``cell_results`` (the same index): the estimated
        correlation between the pairs' tests. The diagonal is 1, and rows and columns of pairs not tested (or, by
        permutation, whose z is the same in every permutation) are NaN.
        """
        from . import _core

        if method not in ("cr2", "permutation"):
            raise ValueError("method must be 'cr2' or 'permutation'.")
        if self.unit_influence is not None:
            return self._influence_correlation(method)
        if self.survival:
            raise ValueError("the result has no unit_influence: refit the survival outcome with spicyr 2.0.0 or later.")
        if self.r is not None and len(self.r) > 1:
            raise ValueError(
                "test_correlation() needs one radius (or k): with several radii each pair's test combines them."
            )
        if self.condition_information is None:
            raise ValueError(
                "the result has neither condition_information nor unit_influence: refit it with this version of spicyr."
            )
        tab = self.cell_results
        if "adjusted_for" in tab.columns:
            raise ValueError(
                "the result has no unit_influence for its adjusted tests: refit it with this version of spicyr."
            )
        if self.variance is not None and self.variance != "cr2":
            raise ValueError('test_correlation() needs variance="cr2".')
        if method == "permutation" and (
            isinstance(n_permutations, bool)
            or not np.isscalar(n_permutations)
            or not np.isfinite(n_permutations)
            or not 2 <= n_permutations <= 1e7
        ):
            raise ValueError("`n_permutations` must be a number from 2 to 1e7.")
        if isinstance(cores, bool) or not np.isscalar(cores) or not np.isfinite(cores) or cores < 1:
            raise ValueError("`cores` must be a positive number of threads.")
        labels = list(tab.index)
        # the patients as spicy() codes them (images with no subject are one patient)
        unit = self.subject if self.subject is not None else self.image_ids
        codes, units = pd.factorize(pd.Series(unit, dtype=object), sort=False, use_na_sentinel=False)
        group = np.array([-1 if c is None else self.levels.index(c) for c in self.condition], dtype=np.int32)
        tested = tab["p_value"].notna().to_numpy()
        y = np.array([self.pairwise_assoc[k] for k in labels], dtype=float).reshape(len(labels), len(group))
        w = np.array([self.image_weights[k] for k in labels], dtype=float).reshape(len(labels), len(group))
        y[~tested, :] = np.nan
        w[~tested, :] = np.nan
        R, difference, se, _ = _core.test_correlation(
            y,
            w,
            codes.astype(np.int32),
            group,
            len(units),
            self.condition_information.loc[labels].to_numpy(float),
            0 if method == "cr2" else int(n_permutations),
            np.zeros(0, dtype=np.int32),
            int(cores),
        )
        # the per-image values must be those of the reported tests
        d0 = tab["excess_difference"].to_numpy(float)[tested]
        s0 = tab["se"].to_numpy(float)[tested]
        ok = (np.abs(difference[tested] - d0) <= 1e-8 * np.maximum(np.abs(d0), s0)) & (
            np.abs(se[tested] - s0) <= 1e-8 * s0
        )
        if not ok.all():
            raise ValueError(
                "the per-image effects and weights do not give the tests (an adjusted test or a variance other than CR2?)."
            )
        return pd.DataFrame(R, index=tab.index.copy(), columns=tab.index.copy())

    def _influence_correlation(self, method):
        """The cross-products of the patients' CR2 contributions to the tests of ``p_value`` (unit_influence)."""
        if method != "cr2":
            raise ValueError(
                'test_correlation() takes method="permutation" for two conditions without adjustment only; use '
                'method="cr2".'
            )
        if self.variance is not None and self.variance != "cr2":
            raise ValueError('test_correlation() needs variance="cr2".')
        tab = self.cell_results
        missing = [k for k in tab.index if k not in self.unit_influence.index]
        if missing:
            raise ValueError(f"unit_influence has no row for {len(missing)} pair(s), for example {missing[0]}.")
        P = self.unit_influence.loc[list(tab.index)].to_numpy(float, copy=True)
        tested = tab["p_value"].notna().to_numpy()
        P[~tested, :] = np.nan
        se = np.sqrt((P**2).sum(axis=1))
        s0 = tab["score_se" if self.survival else "se"].to_numpy(float)
        if not (np.abs(se[tested] - s0[tested]) <= 1e-8 * s0[tested]).all():
            raise ValueError("the patients' contributions (unit_influence) do not give the standard errors.")
        U = P / se[:, None]
        R = U @ U.T
        R[np.diag_indices_from(R)] = np.where(tested, 1.0, np.nan)
        return pd.DataFrame(R, index=tab.index.copy(), columns=tab.index.copy())

    # --- accessors -----------------------------------------------------------------------------------
    def top_pairs(
        self,
        n: int | None = _ALL_BELOW_CUTOFF,
        coef: str | None = None,
        adj: str = "fdr",
        cutoff: float | None = None,
        figures: int | None = None,
        from_=None,
        to=None,
        full: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        """The most significant pairs, or the results of chosen pairs, as spicyR's ``topPairs()``.

        One row per pair (and per level with more than two conditions), most significant first, with the pair
        (``"from__to"``) as index. The columns are those of the test: ``from``, ``to``, ``side``, ``excess_ref`` and
        ``excess_comp`` (the average effect in the reference and the comparison group), ``excess_difference``,
        ``p_value`` and ``p_adj``; with several radii, ``r``, the radius with the strongest evidence; with
        covariates, the effect and p-value of each (``<covariate>_effect``, ``<covariate>_p_value``); for survival,
        ``hazard_ratio_sd``. ``full=True`` gives every column of :attr:`cell_results`.

        Parameters
        ----------
        n
            The number of pairs to list (10 by default). ``None`` lists every pair, as does leaving ``n`` out when
            ``cutoff`` is given.
        coef
            With more than two conditions, the level to list (``"III"`` or ``"conditionIII"``).
        adj
            The p-value adjustment: ``"fdr"`` (or ``"BH"``), Benjamini-Hochberg across all pairs.
        cutoff
            List only the pairs whose adjusted p-value is at most ``cutoff``.
        figures
            Round to ``figures`` significant figures, as R's ``signif()``.
        from_, to
            Only the pairs with these ``from`` and ``to`` cell types (one or several; ``from`` also works as a
            keyword).
        full
            Every column of the test, not only the main ones.
        """
        from_ = _from_alias(from_, kwargs)
        if n is _ALL_BELOW_CUTOFF:
            n = None if cutoff is not None else 10
        if adj not in ("fdr", "BH"):
            raise ValueError("only adj = 'fdr' (Benjamini-Hochberg) is available.")
        tab = self.cell_results
        if coef is not None and "level" in tab.columns:
            level = str(coef).removeprefix("condition")
            if level not in set(tab["level"]):
                raise ValueError(f"coef must be one of {list(dict.fromkeys(tab['level']))}")
            tab = tab[tab["level"] == level]
        if not full:
            effects = [c for c in tab.columns if c.endswith("_effect")]
            covariates = [c for e in effects for c in (e, e.removesuffix("_effect") + "_p_value")]
            tab = tab[[c for c in [*_MAIN_COLUMNS, *covariates] if c in tab.columns]]
        tab = _pick_pairs(tab, from_, to)
        tab = tab.sort_values("p_value", kind="stable")
        if cutoff is not None:
            tab = tab[tab["p_adj"] <= cutoff]
        if n is not None:
            tab = tab.head(n)
        tab = tab.copy()
        if figures is not None:
            for c in tab.columns:
                if tab[c].dtype.kind == "f":
                    tab[c] = _signif(tab[c].to_numpy(), figures)
        return tab

    def top_follow_ups(
        self,
        n: int | None = None,
        from_=None,
        to=None,
        significant: bool = False,
        figures: int | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """The follow-up comparisons of two levels, for more than two conditions, as spicyR's ``topFollowUps()``.

        With more than two conditions, each pair is first tested by the overall test (are all the levels equal?).
        The pairs it calls, by BH at level ``alpha`` (the argument of :func:`spicyr.spicy`, 0.05 by default), are
        followed up: every two levels are compared, each by the two-condition test on the patients of those two
        levels only, with their own between-image and between-patient variances, the same rules for not testing and
        the same adjustments; the pair's ``side`` stays the one chosen from every image. Within a pair the
        comparisons are Bonferroni-corrected at the Benjamini-Bogomolov level alpha R / m (R the pairs called, m the
        pairs with an overall test): a comparison is ``significant`` when ``p_value <= p_threshold``,
        ``p_threshold = alpha R / (m K)`` with K the comparisons tested in the pair (``n_comparisons``).

        One row per called pair and comparison (``level_ref`` is the reference of the comparison, ``level_comp``
        the other level): ``excess_ref``, ``excess_comp``, ``excess_difference``, ``se``, ``df``, ``p_value``,
        ``p_threshold``, ``significant``, the pair's ``overall_p_value`` and ``overall_p_adj``, ``n_comparisons``,
        ``tau2`` and ``not_tested``; ``side`` and ``tau2_image`` for the extra fraction; with adjustment,
        ``adjusted_for`` and the unadjusted difference and p-value. Sorted by the overall p-value, then the
        comparison's p-value.

        Parameters
        ----------
        n
            The number of rows to list (all by default).
        from_, to
            Only the pairs with these ``from`` and ``to`` cell types (``from`` also works as a keyword).
        significant
            Only the significant comparisons.
        figures
            Round to ``figures`` significant figures, as R's ``signif()``.
        """
        from_ = _from_alias(from_, kwargs)
        if self.method != "cell" or "overall_p_value" not in self.cell_results.columns:
            raise ValueError("follow-up comparisons are made by spicy() (cell method) with more than two conditions.")
        fu = self.follow_up_results
        if fu is None:
            raise ValueError("these results have no follow-up comparisons.")
        if from_ is not None:
            fu = fu[fu["from"].isin([from_] if isinstance(from_, str) else list(from_))]
        if to is not None:
            fu = fu[fu["to"].isin([to] if isinstance(to, str) else list(to))]
        if significant:
            fu = fu[fu["significant"].eq(True).to_numpy()]
        fu = fu.sort_values(["overall_p_value", "p_value"], kind="stable", na_position="last")
        if n is not None:
            fu = fu.head(n)
        fu = fu.copy()
        if figures is not None:
            for c in fu.columns:
                if fu[c].dtype.kind == "f":
                    fu[c] = _signif(fu[c].to_numpy(), figures)
        return fu

    def bind(self, pair: str | None = None, from_=None, to=None, parent=None, **kwargs) -> pd.DataFrame:
        """The per-image values of every pair, or of one pair, as spicyR's ``bind()``.

        One row per image, with the image IDs as index: ``imageID``, ``condition``, ``subject`` (if given) and one
        column per pair, named ``"from__to"`` (only ``pair`` if given). With ``from_`` and ``to``, a table of that
        pair alone, with its effect in a column ``effect`` and each image's ``weight`` in the test, to look up the
        images behind one pair. ``NaN`` where the pair could not be measured in an image.
        """
        from_ = _from_alias(from_, kwargs)
        out = pd.DataFrame({"imageID": self.image_ids}, index=pd.Index(self.image_ids))
        if self.condition is not None:
            out["condition"] = self.condition
        if self.subject is not None:
            out["subject"] = self.subject
        if from_ is not None or to is not None:
            if not (isinstance(from_, str) and isinstance(to, str)):
                raise ValueError("give one `from_` and one `to` cell type.")
            key = "__".join([from_, to] + ([parent] if parent is not None else []))
            if key not in self.pairwise_assoc:
                raise KeyError(f"pair {from_} -> {to} not found in the results.")
            out["effect"] = self.pairwise_assoc[key]
            out["weight"] = self.image_weights.get(key, np.full(len(out), np.nan))
            return out
        keys = [pair] if pair is not None else list(self.pairwise_assoc)
        for k in keys:
            out[k] = self.pairwise_assoc[k]
        return out

    def radius_plot(self, from_=None, to=None, ax=None, **kwargs):
        """The evidence for pairs at each radius, as spicyR's ``radiusPlot()``.

        For a result with several radii, plots -log10 of the p-value of each chosen pair at every radius, one line
        per pair, to show the scale at which the evidence is strongest. The combined p-value over the radii is in
        :meth:`top_pairs`. ``from_`` and ``to`` choose the pairs (one or several cell types each; every pair
        between them).

        Returns
        -------
        The matplotlib axes.
        """
        import matplotlib.pyplot as plt

        from_ = _from_alias(from_, kwargs)
        tab = self.radius_results
        if tab is None:
            raise ValueError("radius_plot() needs a result of spicy() with several radii.")
        tab = _pick_pairs(tab, from_, to)
        pair = tab["from"].astype(str) + " → " + tab["to"].astype(str)
        what = "association with survival" if self.survival else " vs ".join(reversed(self.levels))
        ax = ax or plt.figure(figsize=(6, 4), layout="constrained").gca()
        for label in dict.fromkeys(pair):
            g = tab[(pair == label).to_numpy()].sort_values("r")
            ax.plot(g["r"], -np.log10(g["p_value"].to_numpy(float)), marker="o", label=label)
        ax.set_ylim(bottom=0)
        ax.set(xlabel="radius", ylabel=f"-log10 p at each radius, {what}")
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
        ax.spines[["top", "right"]].set_visible(False)
        return ax

    def box_plot(self, from_: str, to: str, ax=None, interactive: bool = False):
        """Per-image excess of one pair by condition, with a point per image behind each box.

        The Python version of spicyR's ``spicyBoxPlot()``.

        Each point is sized by how much the image contributes to the test (its weight in the frailty model,
        relative to the average image of its condition). With ``interactive=True`` the result is a plotly figure:
        hover over a point to see its image, patient, excess and weight, which helps to find images worth
        looking at with :func:`spicyr.plot_image`. Images in which the pair was not tested are not shown.
        """
        key = f"{from_}__{to}"
        if key not in self.pairwise_assoc:
            raise KeyError(f"pair {from_} -> {to} not found in the results.")
        d = self.bind(from_=from_, to=to).rename(columns={"effect": "excess"})
        if "subject" not in d.columns:
            d["subject"] = d["imageID"]
        d = d[np.isfinite(d["excess"].to_numpy(float))]
        if self.continuous:
            return self._scatter(d, from_, to, key, ax, interactive)
        d["relative"] = d["weight"] / d.groupby("condition")["weight"].transform("mean")
        groups = [g for g in (self.levels or []) if (d["condition"] == g).any()]
        sized = bool(np.isfinite(d["relative"]).any())
        if self.effect in ("fraction", "allocation"):
            ylabel, title = f"Extra fraction of {to} next to {from_}<br>(beyond chance)", f"{to} next to {from_}"
        else:
            ylabel, title = f"Extra {from_} per {to}<br>(beyond chance)", f"{from_} around {to}"
        if interactive:
            return self._box_plotly(d, groups, sized, ylabel, title)
        import matplotlib.pyplot as plt

        ax = ax or plt.figure(figsize=(4.5, 4.5)).gca()
        rng = np.random.default_rng(1)
        for i, g in enumerate(groups, start=1):
            z = d[d["condition"] == g]
            size = 25 * z["relative"].to_numpy(float) if sized else 12
            ax.scatter(
                i + rng.uniform(-0.2, 0.2, len(z)), z["excess"], s=size, color="grey", alpha=0.45, lw=0, zorder=1
            )
        bp = ax.boxplot(
            [d.loc[d["condition"] == g, "excess"].to_numpy() for g in groups],
            widths=0.55,
            showfliers=False,
            patch_artist=True,
            zorder=2,
        )
        for patch, colour in zip(bp["boxes"], plt.cm.tab10.colors, strict=False):
            patch.set(facecolor=(*colour, 0.3), edgecolor="black")
        for med in bp["medians"]:
            med.set_color("black")
        if sized:
            for v in (0.5, 1.0, 1.5):
                ax.scatter([], [], s=25 * v, color="grey", alpha=0.45, lw=0, label=f"{v:g}")
            ax.legend(title="Relative\nweight", frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
        ax.set_xticks(range(1, len(groups) + 1), groups)
        ax.axhline(0, color="grey", lw=0.8, ls="--", zorder=0)
        ax.set_ylabel(ylabel.replace("<br>", "\n"))
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
        return ax

    def _scatter(self, d, from_, to, key, ax, interactive):
        """A continuous condition: the per-image excess against the condition, with the fitted slope."""
        d = d[np.isfinite(d["condition"].to_numpy(float))]
        if self.effect in ("fraction", "allocation"):
            ylabel, title = f"Extra fraction of {to} next to {from_}\n(beyond chance)", f"{to} next to {from_}"
        else:
            ylabel, title = f"Extra {from_} per {to}\n(beyond chance)", f"{from_} around {to}"
        b = self.coefficient.loc[key].to_numpy(float)
        x = d["condition"].to_numpy(float)
        xs = np.array([x.min(), x.max()])
        line = b[0] + b[1] * (xs - x.mean())  # the excess at these images' mean condition, and the slope
        if interactive:
            import plotly.graph_objects as go

            fig = go.Figure(
                go.Scatter(
                    x=x,
                    y=d["excess"],
                    mode="markers",
                    marker={"color": "grey", "opacity": 0.6},
                    text=d["imageID"],
                    name="images",
                )
            )
            if np.all(np.isfinite(b)):
                fig.add_trace(go.Scatter(x=xs, y=line, mode="lines", line={"color": "#D73027"}, name="fit"))
            fig.update_layout(
                title=title,
                xaxis_title="condition",
                yaxis_title=ylabel.replace("\n", "<br>"),
                template="simple_white",
                showlegend=False,
            )
            return fig
        import matplotlib.pyplot as plt

        ax = ax or plt.figure(figsize=(4.5, 4.5)).gca()
        ax.scatter(x, d["excess"], s=12, color="grey", alpha=0.6, lw=0)
        if np.all(np.isfinite(b)):
            ax.plot(xs, line, color="#D73027")
        ax.axhline(0, color="grey", lw=0.8, ls="--", zorder=0)
        ax.set_xlabel("condition")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
        return ax

    def _box_plotly(self, d, groups, sized, ylabel, title):
        try:
            import plotly.graph_objects as go
        except ImportError as e:
            raise ImportError("interactive=True needs plotly: pip install plotly") from e
        fig = go.Figure()
        rng = np.random.default_rng(1)
        for i, g in enumerate(groups):
            z = d[d["condition"] == g]
            hover = (
                "image: "
                + z["imageID"].astype(str)
                + np.where(z["subject"] != z["imageID"], "<br>patient: " + z["subject"].astype(str), "")
                + "<br>excess: "
                + z["excess"].map(lambda v: f"{v:.3g}")
                + (("<br>relative weight: " + z["relative"].map(lambda v: f"{v:.2g}")) if sized else "")
            )
            fig.add_trace(
                go.Scatter(
                    x=i + rng.uniform(-0.2, 0.2, len(z)),
                    y=z["excess"],
                    mode="markers",
                    marker={
                        "size": (4 + 6 * np.sqrt(z["relative"].to_numpy(float))) if sized else 6,
                        "color": "grey",
                        "opacity": 0.5,
                        "line": {"width": 0},
                    },
                    text=hover,
                    hoverinfo="text",
                    name=g,
                    showlegend=False,
                )
            )
            fig.add_trace(
                go.Box(
                    x=np.full(len(z), i),
                    y=z["excess"],
                    name=g,
                    boxpoints=False,
                    width=0.55,
                    fillcolor=_TAB10_RGBA[i % len(_TAB10_RGBA)],
                    line={"color": "black", "width": 1},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        fig.add_hline(y=0, line_dash="dash", line_color="grey", line_width=1)
        fig.update_layout(
            title=title,
            yaxis_title=ylabel,
            template="simple_white",
            width=520,
            height=480,
            xaxis={"tickmode": "array", "tickvals": list(range(len(groups))), "ticktext": groups},
        )
        return fig

    def signif_plot(
        self,
        fdr: bool = False,
        breaks=None,
        comparison_group: str | None = None,
        colours=("#4575B4", "white", "#D73027"),
        marks_to_plot=None,
        cutoff: float = 0.05,
        ax=None,
        min_p: float = 0,
    ):
        """Bubble plot of every pair, as spicyR's ``signifPlot()``.

        Each pair is a disc at (to, from). Its left half is coloured by the excess in the reference condition and
        its right half by the excess in the comparison condition (for a continuous condition, one SD across images
        below and above the condition's mean); the radius grows with -log10 p (the BH-adjusted p
        with ``fdr=True``), and a black
        ring marks p (or, with ``fdr=True``, the BH-adjusted p) below ``cutoff``. ``breaks`` is
        ``(low, high, step)`` for the colour scale. For survival results each disc is one colour: the log hazard
        ratio per SD.

        ``marks_to_plot`` gives the cell types to include, in the order to draw them (the first at the top and at the
        left), for example to put related cell types together; by default every type, in alphabetical order. p-values
        below ``min_p`` are drawn at the size of ``min_p``, so that a few very small ones do not shrink every other
        bubble: with ``min_p=0.001``, every (adjusted, with ``fdr=True``) p-value of 0.001 or less has the largest
        bubble. The default, 0, is no limit. Only the sizes change.
        """
        if isinstance(min_p, bool) or not np.isscalar(min_p) or not isinstance(min_p, (int, float, np.number)):
            raise ValueError("`min_p` must be one number, at least 0 and below 1.")
        if not 0 <= min_p < 1:
            raise ValueError("`min_p` must be one number, at least 0 and below 1.")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
        from matplotlib.lines import Line2D
        from matplotlib.patches import Circle, Wedge

        t = self.cell_results
        if self.survival:
            pv, a, b = t["p_value"].to_numpy(float), t["log_hr_sd"].to_numpy(float), t["log_hr_sd"].to_numpy(float)
            fr_, to_ = t["from"].to_numpy(), t["to"].to_numpy()
        elif self.continuous:
            if comparison_group is not None:
                raise ValueError("`comparison_group` is for a condition with groups; this condition is continuous.")
            coef = "condition"
            cf = self.coefficient
            sdx = np.nanstd(np.asarray(self.condition, dtype=float), ddof=1)
            pv = self.p_value[coef].to_numpy(float)
            a = cf["(Intercept)"].to_numpy(float) - sdx * cf[coef].to_numpy(float)
            b = cf["(Intercept)"].to_numpy(float) + sdx * cf[coef].to_numpy(float)
            ft = self.p_value.index.to_series().str.split("__", n=1, expand=True)
            fr_, to_ = ft[0].to_numpy(), ft[1].to_numpy()
        else:
            cond = [c for c in self.p_value.columns if c.startswith("condition")]
            coef = cond[0] if comparison_group is None else f"condition{comparison_group}"
            if coef not in cond:
                raise ValueError(f"comparison_group must be one of {[c[len('condition') :] for c in cond]}")
            cf = self.coefficient
            pv = self.p_value[coef].to_numpy(float)
            a = cf["(Intercept)"].to_numpy(float)  # reference condition
            b = a + cf[coef].to_numpy(float)  # comparison condition
            ft = self.p_value.index.to_series().str.split("__", n=1, expand=True)
            fr_, to_ = ft[0].to_numpy(), ft[1].to_numpy()
        if fdr:
            pv = p_adjust_bh(pv)
        sig = pv < cutoff
        size = -np.log10(np.maximum(pv, min_p))
        # the order asked for, if any
        if marks_to_plot is None:
            marks = sorted(set(fr_) | set(to_))
        else:
            marks = list(dict.fromkeys([marks_to_plot] if isinstance(marks_to_plot, str) else marks_to_plot))
        keep = np.isin(fr_, marks) & np.isin(to_, marks)
        shown_to, shown_from = set(to_[keep]), set(fr_[keep])
        xs = [m for m in marks if m in shown_to]
        ys = [m for m in marks if m in shown_from]
        if marks_to_plot is not None:
            ys = ys[::-1]  # the first at the top
        xi = {v: k for k, v in enumerate(xs)}
        yi = {v: k for k, v in enumerate(ys)}

        vals = np.concatenate([a[keep], b[keep]])
        if breaks is None:
            lo, hi = np.round(np.nanmin(vals), 1), np.round(np.nanmax(vals), 1)
            ticks = np.linspace(lo, hi, 6)
        else:
            lo, hi = breaks[0], breaks[1]
            ticks = np.round(np.arange(lo, hi + breaks[2] / 2, breaks[2]), 10) + 0.0  # 0, not -1e-16
        lo, hi = min(lo, -1e-9), max(hi, 1e-9)  # the scale is centred on 0
        cmap = LinearSegmentedColormap.from_list("spicy", list(colours))
        norm = TwoSlopeNorm(vcenter=0.0, vmin=lo, vmax=hi)
        smax = np.nanmax(size[keep]) if keep.any() else 1.0

        if ax is None:
            fig = plt.figure(figsize=(0.42 * len(xs) + 2.6, 0.42 * len(ys) + 1.6), layout="constrained")
            ax = fig.gca()
        for k in np.flatnonzero(keep):
            if not np.isfinite(size[k]):
                continue
            x, y = xi[to_[k]], yi[fr_[k]]
            rad = max(size[k] / smax / 2, 0.15)
            ca = cmap(norm(np.clip(a[k], lo, hi)))
            cb = cmap(norm(np.clip(b[k], lo, hi)))
            ax.add_patch(Wedge((x, y), rad, 90, 270, facecolor=ca, edgecolor="none"))  # left: reference
            ax.add_patch(Wedge((x, y), rad, -90, 90, facecolor=cb, edgecolor="none"))  # right: comparison
            if sig[k]:
                ax.add_patch(Circle((x, y), rad, fill=False, edgecolor="black", linewidth=1))
        ax.set_xlim(-0.6, len(xs) - 0.4)
        ax.set_ylim(-0.6, len(ys) - 0.4)
        ax.set_aspect("equal")
        ax.set_xticks(range(len(xs)), xs, rotation=45, ha="right")
        ax.set_yticks(range(len(ys)), ys)
        ax.set_xlabel("to (centre)")
        ax.set_ylabel("from (neighbour)")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cbar = plt.colorbar(sm, ax=ax, fraction=0.04, pad=0.02, ticks=ticks)
        labels = [f"{v:.3g}" for v in ticks]
        labels[0], labels[-1] = "avoidance", "attraction"
        cbar.set_ticklabels(labels)
        cbar.set_label("log HR per SD" if self.survival else "Localisation (excess)")

        # legends: significance ring, -log10 p sizes, and (two conditions) which half is which
        handles = [
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                markerfacecolor="none",
                markeredgecolor="black",
                markersize=10,
                label=("BH-adjusted p" if fdr else "p-value") + f" < {cutoff}",
            )
        ]
        size_labels = {q: f"{q:g}" for q in np.unique(np.round(np.linspace(smax / 4, smax, 3), 1))}
        if (pv[keep] < min_p).any():
            # the largest size stands for every p-value below min_p
            size_labels = {q: v for q, v in size_labels.items() if q < 0.9 * smax}
            size_labels[smax] = f"{smax:.2g} or more"
        for q, size_label in size_labels.items():
            handles.append(
                Line2D(
                    [],
                    [],
                    marker="o",
                    ls="",
                    color="grey",
                    alpha=0.6,
                    markersize=2 * 18 * max(q / smax / 2, 0.15),
                    label=size_label,
                )
            )
        fig = ax.figure
        fig.legend(
            handles=handles[1:],
            title="-log10 adjusted p" if fdr else "-log10 p",
            loc="upper left",
            bbox_to_anchor=(1.0, 0.95),
            frameon=False,
            fontsize=8,
            title_fontsize=9,
            labelspacing=1.2,
            borderpad=0.2,
        )
        fig.legend(handles=handles[:1], loc="upper left", bbox_to_anchor=(1.0, 0.55), frameon=False, fontsize=8)
        if not self.survival:
            # which half is which condition: half-disc symbols, as spicyR's legend
            from matplotlib.legend_handler import HandlerBase

            class _Half(HandlerBase):
                def __init__(self, left):
                    super().__init__()
                    self.left = left

                def create_artists(self, legend, orig, x0, y0, width, height, fontsize, trans):
                    r = 0.45 * height
                    th = (90, 270) if self.left else (-90, 90)
                    return [Wedge((x0 + width / 2, y0 + height / 2), r, *th, facecolor="grey", transform=trans)]

            ref, comp = (
                ("mean - 1 SD", "mean + 1 SD") if self.continuous else (self.levels[0], coef[len("condition") :])
            )
            hl, hr = Line2D([], []), Line2D([], [])
            fig.legend(
                handles=[hl, hr],
                labels=[ref, comp],
                handler_map={hl: _Half(True), hr: _Half(False)},
                title="Condition",
                loc="upper left",
                bbox_to_anchor=(1.0, 0.42),
                frameon=False,
                fontsize=8,
                title_fontsize=9,
                handleheight=1.6,
                handlelength=1.6,
            )
        return ax

    def __repr__(self):
        t = self.cell_results
        n = len(t[["from", "to"]].drop_duplicates())
        what = (
            "association with survival"
            if self.survival
            else "slope on the condition"
            if self.continuous
            else "; ".join(f"{l} vs {self.levels[0]}" for l in self.levels[1:])
        )
        scale = (
            f"k = {self.k} nearest neighbours" if self.k is not None else "r = " + ", ".join(f"{v:g}" for v in self.r)
        )
        lines = [f"spicyr (cell-level test): {n} pairs, {what}, {scale}"]
        unit = self.subject if self.subject is not None else self.image_ids
        groups = ""
        if self.condition is not None and self.continuous:
            x = np.asarray(self.condition, dtype=float)[~pd.Series(unit).duplicated().to_numpy()]
            groups = f" (condition from {_signif1(float(np.nanmin(x)), 3):g} to {_signif1(float(np.nanmax(x)), 3):g})"
        elif self.condition is not None:
            first = ~pd.Series(unit).duplicated().to_numpy()  # each patient's condition, from its first image
            count = pd.Series(np.asarray(self.condition, dtype=object)[first]).value_counts()
            groups = " (" + ", ".join(f"{l} {int(count.get(l, 0))}" for l in self.levels) + ")"
        if self.subject is None:
            lines.append(f"Units: {len(self.image_ids)} images{groups}; no subject given: each image is a patient")
        else:
            lines.append(f"Units: {len(set(self.subject))} patients{groups} with {len(self.image_ids)} images")
        if "adjusted_for" in t.columns:
            adj = [a for a in t["adjusted_for"].unique() if not a.startswith("none")]
            parts = list(dict.fromkeys(p for a in adj for p in a.split("+")))
            if parts:
                note = " (unadjusted test in the unadjusted_* columns)" if "unadjusted_p_adj" in t.columns else ""
                lines.append(f"Adjusted for: {', '.join(parts)}{note}")
            novar = int((t["adjusted_for"] == "none (no_variation)").sum())
            noinfo = int((t["adjusted_for"] == "none (no_information)").sum())
            few = int((t["adjusted_for"] == "none (few_effective_units)").sum())
            tdf = int((t["adjusted_for"] == "none (too_few_df)").sum())
            fallback = (
                0
                if self.survival
                else int(t["adjusted_for"].str.startswith("none (").sum()) - novar - noinfo - few - tdf
            )
            if fallback:
                lines.append(f"{fallback} pairs could not be adjusted and are reported unadjusted (see adjusted_for)")
            if novar:
                lines.append(f'{novar} pairs have no variation (adjusted_for "none (no_variation)") and are not tested')
            if noinfo:
                lines.append(
                    f"{noinfo} pairs have a condition with no informative patient "
                    '(adjusted_for "none (no_information)") and are not tested'
                )
            if few:
                lines.append(
                    f"{few} pairs have a condition with too few effective patients "
                    '(adjusted_for "none (few_effective_units)") and are not tested'
                )
            if tdf:
                lines.append(
                    f'{tdf} pairs have fewer than 1 degree of freedom (adjusted_for "none (too_few_df)") and are not '
                    "tested"
                )
        untested = (
            int(t["not_tested"].notna().sum())
            if self.survival
            else int(t["p_value"].isna().sum())
            if "adjusted_for" not in t.columns
            else 0
        )
        if untested and self.survival:
            lines.append(f"{untested} pairs are not tested (p_value NaN; see not_tested)")
        elif untested:
            lines.append(
                f"{untested} pairs are not tested (p_value NaN: no variation, a condition with no informative "
                "patient, one with too few effective patients, or too few degrees of freedom)"
            )
        sig = f"BH-adjusted p < 0.05: {int((t['p_adj'] < 0.05).sum())} pairs"
        if "unadjusted_p_adj" in t.columns:
            sig += f" ({int((t['unadjusted_p_adj'] < 0.05).sum())} without adjustment)"
        if "overall_p_adj" in t.columns:
            first = (t["level"] == t["level"].iloc[0]).to_numpy()
            sig += (
                "\nOverall test (every level against the reference), BH-adjusted p < 0.05: "
                f"{int((t.loc[first, 'overall_p_adj'] < 0.05).sum())} pairs"
            )
        fu = self.follow_up_results
        if fu is not None and len(fu):
            sig += (
                f"\nFollow-up comparisons of the {len((fu['from'] + '__' + fu['to']).unique())} pairs called at "
                f"alpha = {self.alpha:g}: {int(fu['significant'].eq(True).sum())} of {int(fu['p_value'].notna().sum())} "
                "significant at the Benjamini-Bogomolov level. See top_follow_ups()."
            )
        lines += [sig, "See top_pairs()."]
        return "\n".join(lines)
