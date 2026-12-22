# spicyr news

## 2.0.0

First release on PyPI: `pip install spicyr`. It matches spicyR 2.1.8, and the core is synced from it.

- `signif_plot()` has `min_p`: p-values below it are drawn at its size, so that a few very small p-values do not shrink
  every other bubble. The default, 0, draws the sizes as before.
- `signif_plot()` follows the order of `marks_to_plot`, with the first at the top and at the left. It sorted them
  alphabetically before, with the first at the bottom. Without `marks_to_plot` the order is unchanged.
- `spicy()` returns `unit_influence`, each patient's CR2 contribution to every test, for survival outcomes, adjusted
  tests (covariates or `adjust_abundance`), a continuous condition and more than two conditions (one row per pair and
  level), at one radius. Its squares sum to the square of the test's standard error. No test changes.
- `SpicyResults.test_correlation()` takes these results (`method="cr2"`).
- A covariate with a single value in the data is refused with a message that names it.
- The error for a subject whose samples have different conditions says what to do instead.

## 1.99.48

- The README, the tutorial and the new `CITATION.cff` cite the paper of the test, Dohadwalla et al. (2026), bioRxiv,
  doi:10.64898/2026.11.17.767438.

## 1.99.47

- `spicy()`, cell method with soft `cell_weights`: the mean and variance of a label with itself (and of a group with
  its subtype) under random labelling now come by default from a closed form that corrects every pair of cells
  exactly for sampling without replacement (exact for up to two cells, second order in 1 / cells). Its cost no longer
  grows with cells x neighbourhood size^2, and each image's neighbour structure is built once per fit.
  `self_variance="exact"` keeps the exact moments. As in spicyR 2.1.1; the core is synced from spicyR 2.1.1.

## 1.99.46

- The two-condition test (CR2, no adjustment) corrects its t for skewness before taking the p-value: Hall's
  transformation t + k t^2 / 3 + k^2 t^3 / 27 + k / 6 with k the skewness of the difference, from the patients'
  residuals pooled over both conditions and weighted as in the test, shrunk by its own uncertainty (g^3 / (g^2 + V),
  V the delta-method variance of the skewness from the patients' residuals), so that the correction fades out when the
  skewness is poorly estimated; a condition with fewer than 3 patients gets no correction. With conditions of unequal
  size (e.g. 20% v 80% of patients), right-skewed patient effects made the t skewed, with too many small p-values on
  the side of a lower mean in the smaller condition. The difference, standard error and df are unchanged; p-values of
  equal-sized conditions barely change. Adjusted designs, the tests of more than two conditions against the reference
  (the follow-up comparisons of two levels are corrected), a continuous condition, survival and
  `variance="hartung_knapp"` are not corrected. `SpicyResults.test_correlation(method="permutation")` and the
  combination over radii use the corrected t. As in spicyR 1.99.61; the core is synced from spicyR 1.99.61.
- `spicy()`: the extra fraction is `effect="fraction"` (the default), the name used in the spicyR 2 paper.
  `effect="allocation"`, its earlier name, is still accepted and gives the same results; results now record effect
  "fraction", and `box_plot()` accepts both. The documentation calls the cell method spicyR v2 and the image method
  spicyR v1. As in spicyR 1.99.62.

## 1.99.45

- `spicy()` with `cell_weights`: a label with itself, and a pair where some `to` cells have `from` weight 1 (a group
  and one of its subtypes, as in a tree of cell populations), are tested under random labelling of all the image's
  cells, each cell keeping its pair of `from` and `to` weights and never its own neighbour, with the exact mean and
  variance of the score under that permutation. Before, pairs of a label with itself were left out, and the cells with
  `from` weight 1 were never candidates for the `to` weights, so CD8 -> T compared CD8 cells with the T cells that are
  not CD8, and T -> CD8 had no `to` cells. With 0/1 weights a label with itself gives the self-pair of that cell type,
  for the allocation and the count effect. Applies to both effects, soft weights, two or more conditions, a
  continuous condition and survival outcomes. Every other pair (labels that share no cells, and soft pairs whose `to`
  cells all have `from` weight below 1) gives the same results as before. As in spicyR 1.99.60; the core is synced
  from spicyR 1.99.60.
- Self-pairs are now among the tested pairs by default, so the adjusted p-values (`p_adj`, `overall_p_adj`) and the
  gate of the follow-up comparisons of more than two conditions are over more pairs.
- With soft weights and the allocation effect these exact moments take time that grows with the number of cells and
  the square of the largest number of neighbours of a cell: about 0.04 s per pair and image of 3000 cells with 4
  neighbours each and 0.4 s with 22, and about 20 s for an image of 20,000 cells with a pile of 150 cells within `r`
  of each other. The count effect and 0/1 weights take about 0.005 to 0.02 s.

## 1.99.44

- Images with no `subject` are one patient, as in spicyR, under every pandas version. Under pandas 2 each such
  image was a patient of its own, and under pandas 3 they were one, so results with missing subjects depended on the
  pandas version. `test_correlation()` codes the patients the same way.

## 1.99.43

- New `SpicyResults.test_correlation()`: the correlation between the tests of a result (two conditions, one radius or
  `k`, no adjustment, CR2 variance), estimated from the one fit, for a correction for multiple testing that uses it.
  `method="cr2"` (the default) gives the CR2 cross-products: each patient's influence on each pair's difference, whose
  squares sum to the test's se^2; `method="permutation"` permutes the conditions over the patients (`n_permutations`,
  from a fixed seed, the same permutations as spicyR's `testCorrelation()`) and recomputes every test in closed form
  from the patients' summaries and weights, and gives the correlation of the tests' z. As in spicyR 1.99.59.
- With two conditions the result has `condition_information`: for each pair, each condition's information in its
  test (the sum of the patients' weights), which with `pairwise_assoc` and `image_weights` gives every patient's
  summary and weight. Every other field, and every result, is unchanged.

## 1.99.42

- Survival tests with covariates and writing results with string columns to a store work under pandas 3, whose
  arrays are read-only (both raised "assignment destination is read-only"). `spicyr.__version__` reports the package
  version again.

## 1.99.41

- `combine="davies"` is now the default for several radii (it was `"maxT"`), as in spicyR 1.99.58. Davies' bound is a
  closed form that is never smaller than the exact max-T p-value and takes microseconds for any number of radii; in the
  calibration it stayed at or below nominal in every cohort, where max-T was slightly liberal in large cohorts, at the
  cost of p-values about 1.1 times the exact ones with 4 radii and 1.3 to 1.4 times with 8 to 16. `combine="maxT"`
  gives the exact p-value as before. Results with one radius, or with `combine` given, are unchanged.
- The documentation and the tutorial recommend choosing one radius from the relationship of interest when it is known,
  and several radii only when the scale is unknown.

## 1.99.40

- Adjusted tests (covariates, `adjust_abundance=True`) when an adjustment varies between a patient's images (the
  `from` type's share, an image-level covariate): each such column gets a second column, its plain average over the
  patient's images, so the conditions are compared at equal patient averages and the adjustment's effect
  (`<column>_effect`, `abundance_effect`) is its slope within patients. The between-image variance (`tau2_image`) is
  re-estimated within patients after the adjustments, and the patient variance (`tau2`) by Paule-Mandel on the
  patients' average effects and adjustments. Up to 1.99.39 these were the unadjusted values. Adjustments with one
  value per patient, and unadjusted tests, give the same results as before. Applies to two or more conditions, a
  continuous condition, every radius, `cell_weights` and survival.
- More than two conditions: gated follow-up comparisons. For the pairs called by BH on the overall test
  (`overall_p_adj` at most the new `spicy()` argument `alpha`, default 0.05), every two levels are compared, each by
  the two-condition test on the patients of those two levels only, Bonferroni-corrected within the pair at the
  Benjamini-Bogomolov level. They are in the new `follow_up_results` (one row per called pair and comparison:
  `level_ref`, `level_comp`, `excess_ref`, `excess_comp`, `excess_difference`, `se`, `df`, `p_value`, `p_threshold`,
  `significant`, `overall_p_value`, `overall_p_adj`, `n_comparisons`, `tau2`, `not_tested`; `side` and `tau2_image`
  for the allocation effect; `adjusted_for` and the unadjusted difference and p-value with adjustment) and from the
  new `top_follow_ups()`; the printed results count them.
- `combine="maxT"` (the default for several radii) takes any number of radii (it stopped at 6) and its p-value has a
  relative error of about 0.1% at every size of p, instead of an absolute error of 1e-4. The new column
  `maxT_converged` says whether a pair's p-value met that target. The documentation recommends about 4 radii.
- Survival outcomes: patients with no outcome (or with a covariate missing in all their images) are left out before
  anything else, including the pair's side and the between-image variance. Covariates are in both the null Cox model
  (an image-level covariate as the patient's average) and the model of the effect, and the hazard ratio is adjusted
  for them. A survival outcome takes one radius: several radii are now an error. `hr_p_value` is removed (the score
  test's `p_value` is the pair's only p-value); `log_hr_se` stays, model-based and approximate. A pair is tested when
  its informative patients include a death (`not_tested = "no_deaths"`) and a survivor (`"no_survivors"`) and number
  at least q + 2 (`"too_few_units"`). New column `n_deaths`. Every requested pair now has a row, with `not_tested`.
- Every test (two conditions, more than two and their follow-ups, continuous, survival, and the overall test) is not
  done when its Satterthwaite df are below 1 or not finite: `not_tested = "too_few_df"`, p-value NaN, left out of BH
  and of the combination over radii (with adjustment, `adjusted_for = "none (too_few_df)"`).
- The Paule-Mandel estimates no longer cap their search bracket (results of `spicy()` are unchanged).
- Core synced from spicyR 1.99.57 (`adjusted_design`, `max_abs_tail`, the survival test with covariates on both
  sides, bound as `_core.adjusted_design`, `_core.max_abs_tail` and `_core.survival_test`); shared cases regenerated
  with spicyR 1.99.57, with follow-up, max-T, adjusted-design and survival cases added. spicyR's Kontextual changes
  have no counterpart here (spicyr has no Kontextual engine).

## 1.99.39

- The overall test of more than two conditions is faster: core synced from spicyR 1.99.56, which sums the variance
  of its covariance estimate in one pass over the patients instead of over every pair of patients (identical
  results).

## 1.99.38

- `spicy()` takes a continuous condition: a number with more than two values (make it categorical to compare such
  values as groups). Each pair's per-image effect is regressed on the condition in the frailty model, with the
  patient variance by Paule-Mandel under that design; the slope (`excess_slope`, per unit of the condition) has its
  CR2 standard error and Satterthwaite df, and `excess_mean` is the effect at the condition's mean. Covariates and
  `adjust_abundance` work as with groups. One radius. A numeric condition with more than two values was compared
  as groups before. `box_plot()` draws a scatter with the fitted slope, `signif_plot()` colours the halves of each
  disc one SD below and above the condition's mean, and the results print the condition's range.
- More than two conditions: each pair has an overall test (`overall_F`, `overall_df1`, `overall_df2`,
  `overall_p_value`, `overall_p_adj`), the CR2 Wald test of every level equal to the reference with the HTZ
  small-sample F (Tipton and Pustejovsky 2015); with `variance="hartung_knapp"`, floored at CR2. With one contrast it
  is the t test of two groups. `calibration_check()` counts the overall test, and the results print how many pairs
  it finds.
- Core synced from spicyR 1.99.55 (`design_joint_test`); shared cases regenerated with spicyR 1.99.55, with
  continuous and three-condition Hartung-Knapp cases added.

## 1.99.37

- The variance between a patient's images (`tau2_image`) is estimated by Paule-Mandel, as the variance between
  patients already was (it was DerSimonian-Laird, a one-step approximation). With one image per patient nothing
  changes. Core as spicyR 1.99.53.

## 1.99.36

- Builds on Windows again (the core no longer uses `M_PI`; as spicyR 1.99.52).
- Lint fixes; `tests/test_weights.py` compares missing text values alike under every pandas version.

## 1.99.35

- `spicy()` (cell method), allocation effect with a radius: a self-pair's variance counts the neighbours shared by
  nearby cells from `self_variance_cells` (50) cells of each image, scaled up (`self_variance="sampled"`, the
  default): an unbiased estimate. The sampled cells are those with the smallest hash of their coordinates, so the
  results are reproducible, do not depend on the order of the rows, and match spicyR. `"exact"` (as 1.99.33-1.99.34),
  `"geometricSampled"` and `"geometric"` are also available. Cross pairs, the count effect and k nearest neighbours
  are unchanged. As spicyR 1.99.51.
- `tests/shared_cases` regenerated with spicyR 1.99.51.

## 1.99.34

- `spicy()` (cell method) is faster with a radius: each image's neighbours are found in one search, from which the
  totals and the self-pair variances are both computed, and the self-pair variance visits each pair of cells once.
  Results are identical. As spicyR 1.99.49.

## 1.99.33

- Self-pairs (`from_` = `to`): each image's variance is the exact random-labelling variance of the self-pair, for the
  radius graph and for k nearest neighbours (fraction: Var(O); count: Var(O - pL)). It was the variance of a pair of
  two types, which for a self-pair is too small. As spicyR 1.99.48.
- Allocation effect: an image whose room on the pair's side (n_to - E when attracting, E when avoiding) is below one
  cell is not used; the side is chosen first, from every image.
- The variance of the difference is each condition's own CR2 variance; the dispersion is no longer pooled over the
  conditions.
- Every requested pair has a row in `cell_results`; the new column `not_tested` gives why a pair (or a radius) was
  not tested, and its p-value is NaN and not counted in the BH adjustment. With more than two conditions a pair that
  could not be tested is listed instead of stopping the analysis.
- Faster with many patients: each image's patient is looked up directly.
- `tests/shared_cases/make_neff_cases.R` and `make_noinfo_cases.R` (the generators of `neff_expected.json` and
  `noinfo_expected.json`) are now in the repository.

## 1.99.32

- `top_pairs()` shows `side` only with `full=True`: the sign of the effects gives the direction. The tutorial
  describes only the columns `top_pairs()` shows by default. As spicyR 1.99.44.

## 1.99.31

- `top_pairs()` lists the columns of the test: `from`, `to`, `side`, `excess_ref`, `excess_comp`,
  `excess_difference`, `p_value` and `p_adj`, with `r` for several radii, `level` for more than two conditions,
  `hazard_ratio_sd` for survival and each covariate's `<covariate>_effect` and `<covariate>_p_value`. `full=True`
  gives every column of `cell_results`. `from_` and `to` choose pairs (an error names a cell type with no pair),
  `n=None` lists every pair, and with `cutoff` and no `n` every pair below the cutoff is listed, not only the first
  ten. The spicyR 1.x columns `intercept`, `coefficient`, `p.value` and `adj.pvalue` are gone. As spicyR 1.99.42.
- `bind()` has the image IDs as index, and `bind(from_=, to=)` gives one pair's table: `imageID`, `condition`,
  `subject`, `effect` and each image's `weight` in the test.
- `plot_image()` takes several images and draws them as panels of one figure, in the order given, sharing the axes
  and the density scale, and returns the figure.
- `radius_plot()` shows -log10 p at each radius for chosen pairs of a result with several radii, as spicyR's
  `radiusPlot()`.
- `calibration_check()` returns a `SpicyCalibration`, still a DataFrame, with `summary()` (the mean percentage over
  the shuffles at each threshold, with the expected one) and `plot()` (each shuffle against the expected
  percentage).
- The printed results give the patients in each group (`Units: 14 patients (A 7, B 7) with 28 images`) and point to
  `top_pairs()`.
- The tutorial uses these functions in place of hand-written code.
- Shared cases (`tests/shared_cases/make_accessor_cases.R`) check `top_pairs()` and `bind()` against spicyR's
  `topPairs()` and `bind()`.

## 1.99.30

- `write_cell_store()` works with anndata 0.13, which lists `X` among the layers (as `layers[None]`); `X` was
  written a second time there and failed. Tested with anndata 0.13.4, zarr 3.4.1 and pandas 3.0.6 (as CI) and
  with anndata 0.12.19.

## 1.99.29

- `write_cell_store()` writes an AnnData object whole, as spicyR's `writeCellStore()` writes a SpatialExperiment:
  `X`, `layers`, `var`, `obsm`, `varm`, `obsp`, `varp` and `uns` are written by anndata's own `write_elem()`,
  chunked (a sparse matrix's arrays in chunks of `chunk_rows` values, a dense matrix in chunks of whole rows), with
  the table's `obs`, region key and instance IDs as before. An `obsm["spatial"]` that holds the coordinates is
  written as it is.
- The cells of each image are also written as a points element named after the image (x, y and the instance ID
  that links each point to its row of the table), so the table annotates elements of the store and spatialdata reads
  it without warnings. Each chunk of rows is sorted by image and each image's rows appended to its own parquet
  file, so every element is one file and memory stays that of a chunk. `points=False` skips them; image IDs that
  are not valid element names give a warning and no points. Needs pyarrow (in the `store` extra).

## 1.99.28

- `col_test()` takes `subject`: with a table of cells and `feature`, the proportions are then those of each
  patient's cells, all images pooled, and each patient is one unit of the test. As spicyR 1.99.38.
- `col_test(type="wilcox")` reports the median in each group (`"median in group <level>"`), as the t-test reports
  the means.
- `col_test()` matches the rows of `df` to a `condition` Series or DataFrame whose index holds row names of `df`,
  and leaves out rows without a condition; otherwise the condition is taken in row order, as before.
- Values are rounded to two significant digits exactly as R's `signif()` does (scale, round half to even,
  unscale), so the few values that fall on a tie in floating point (such as 0.205000...02, which R rounds to 0.2)
  now match R as well; checked on 2,006 values against R.

## 1.99.27

- `calibration_check()` shuffles the condition (or the survival time and event together) across patients, or across
  images without `subject`, runs `spicy()` on each shuffle and reports the percentage of pairs below each p-value
  threshold: the check the tutorial recommends before trusting a discovery. Patients without a condition keep it
  missing, a categorical condition keeps its categories, and the input is left as it was. As spicyR 1.99.37's
  `calibrationCheck()`.
- `plot_image()` without `from_` and `to` shows every cell of the image, coloured by its cell type, with the same
  colour for a cell type in every image (as spicyR's `plotImage()` since 1.99.33).
- The tutorial is simpler: `imageID` and `cellType` are set once (noted as optional), `ER.Status` is used as it is
  (`neg` is the reference), the two example cores are named and
  drawn with `plot_image()`, the shuffles use `calibration_check()`, and the store section writes the whole data set
  and compares with the results in memory.

## 1.99.26

- Cell weights: `spicy(cell_weights=, weight_labels=)` takes weights in [0, 1], in the order of the cells: a 1-D
  array (numpy array, list or pandas Series) with one weight per cell for its own cell type, for example a quality
  score, or a cells x labels matrix of soft cell type membership (a pandas DataFrame, whose columns are the labels,
  or a numpy array or scipy sparse matrix with `weight_labels`), for example a classifier's confidence. A 1-D array
  is the same as the cells x cell types matrix with each cell's weight in its own type's column. With a matrix,
  `from_` and `to` name labels, which may overlap. A `to` cell counts with its weight, its score is the chance that
  it has a `from` neighbour within `r` if the labels were drawn from the weights (allocation) or the summed `from`
  weight of its neighbours (count), and the null shuffles the `to` weights over the cells whose `from` weight is
  below 1. 0/1 weights give the cell-type results. One radius, cells in memory; pairs of a label with itself are not
  tested. As spicyR 1.99.32 (core synced from it).

## 1.99.25

- A radius is now not tested when a condition's effective patients fall below min(3, m_g / 2), where m_g is the number
  of that condition's patients that contribute at that radius; before, the bound was 3. For conditions of 6 or more
  patients nothing changes. The rule applies wherever the old one did: `spicy()` (both effects, with or without
  adjustment, Hartung-Knapp, and each level with more than two conditions). The label stays
  `"few_effective_units"`.
- Small studies get most of their tests back. Over the small real-data analyses, the radii of the grid that are tested
  rise from 78% to 95%, and a condition of 3 patients can now be tested (none could before).
- Core synced from spicyR 1.99.30.

## 1.99.24

- `spicy()` (both effects) no longer tests a radius where a condition has fewer than 3 effective patients: Kish's
  (sum w)^2 / sum w^2 of the patients' weights in that condition. A patient's weight grows with the information of its
  images, and when the patients do not differ (frailty variance 0) nothing caps it, so one patient with many cells can
  carry nearly all of a condition's weight. Such a radius has p-value NaN (and the unadjusted one; with adjustment,
  `adjusted_for` is `"none (few_effective_units)"`) and is left out of the combination over radii, as a radius with no
  informative patient is. With more than two conditions, a pair where any condition has fewer than 3 is not tested. A
  condition with fewer than 3 patients is never tested, and one with 3 or 4 rarely is.
- The test now shares one dispersion between the conditions. Each condition's CR2 variance is divided by its
  model-based variance, the ratios are averaged with the conditions' numbers of patients as weights, and the
  model-based variance of the difference is multiplied by this average; the Satterthwaite df are unchanged. Before,
  each condition's CR2 variance entered on its own, so with conditions of unequal size and skewed patient effects a
  small condition's low spread set the standard error and the test gave too many small p-values. With adjustment, the
  ratios are those of each condition's coefficient in the adjusted design, and every coefficient's variance (also the
  reported effect of each adjustment) is scaled by their average. `variance="hartung_knapp"` is unchanged.
- Images with a missing condition are now also left out of the choice of an allocation pair's side and of the
  between-image variance (`tau2_image`), so the result equals the one with those images removed, also with adjustment
  and several images per patient.
- Survival is unchanged.
- Calibration, on 11 real-data analyses with 30 relabellings of the conditions between patients each (spicyR 1.99.29,
  which gives the same results), as the share of relabellings with any BH-significant pair over 25 radii (davies): for
  the allocation effect, from 37% to 3.3% in the worst analysis (404 patients, 340 against 64), from 23% to 3.3% in
  the next (one patient carried 99% of a condition's weight), and from 5.2% to 3.0% on average over the other 9; for
  the count effect, from 33% to 3.3%, from 27% to 0% and from 4.1% to 3.0%. With the true labels, BH-significant pairs
  go from 535 to 510 (allocation) and from 641 to 546 (count).
- Of the 62 reference configurations, the 4 of survival and the 2 with Hartung-Knapp and covariates are identical to
  1.99.23's; the 28 of each effect change in their standard errors and p-values.
- The shared C++ core is synced from spicyR 1.99.29.

## 1.99.23

- `spicy()` leaves images whose condition is missing out of the unadjusted test. Before, the test of two conditions
  counted them in the second condition: its excess, the difference, the standard error, the df, the p-value and the
  frailty variance all included them. This affected the test without adjustment and the `unadjusted_*` columns of an
  adjusted test. The adjusted design already left these images out, so its results are unchanged, except where its
  frailty variance is held at the unadjusted value (an added column that varies between the images of a patient, such
  as `adjust_abundance=True` with several images per patient). There the held variance is now that of the images with
  a condition, and the adjusted test changes with it (spicyR#83).
- With more than two conditions, images with a missing condition entered the test with no condition and changed its
  results. They are now left out, as with two conditions.
- The test now equals the one with these images removed, except for two steps that use every image: the side of an
  allocation pair (attraction or avoidance), and the between-image variance (`tau2_image`) when patients have several
  images.
- Results with no missing condition are unchanged: every reference configuration is identical to 1.99.22's.
- The shared C++ core is synced from spicyR 1.99.28, which gives the same results.
