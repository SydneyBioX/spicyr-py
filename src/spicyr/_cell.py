"""spicyR v2: the Python side of the cell-level analysis.

A line-for-line mirror of spicyR's ``R/cell.R``. Everything numeric happens in the shared C++ core; these
functions only prepare inputs, call it and assemble tables, in the same order as the R package so that the
two give the same numbers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from . import _core, _source


def p_adjust_bh(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values, as R's ``p.adjust(p, "BH")`` (NaN kept in place)."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    n = int(ok.sum())
    if n == 0:
        return out
    q = p[ok]
    order = np.argsort(-q, kind="stable")
    ranks = np.arange(n, 0, -1)
    adj = np.minimum.accumulate(n / ranks * q[order])
    res = np.empty(n)
    res[order] = np.minimum(1.0, adj)
    out[ok] = res
    return out


# as_str() lives with the cell sources (labels of image and cell-type codes); kept here for the callers of _cell
as_str = _source.as_str
_r_str_value = _source._r_str_value


# what to do about a subject whose samples have different conditions (paired or longitudinal samples)
_REPEATED_SAMPLES = (
    "spicy() compares subjects and has no test within a subject: keep the images of one condition for each subject "
    "(for example one time point). Do not give the samples as subjects instead: samples of one subject are not "
    "independent."
)


def condition_levels(col: pd.Series) -> list[str]:
    """Levels present in a condition column: categories in order if categorical, else sorted (C locale)."""
    if isinstance(col.dtype, pd.CategoricalDtype):
        present = set(as_str(col).dropna())
        return [c for c in (_r_str_value(c) for c in col.cat.categories) if c in present]
    return sorted(set(as_str(col).dropna()))


def _is_number(col: pd.Series) -> bool:
    """A numeric column (not boolean or categorical): continuous when it has more than two values."""
    return (
        pd.api.types.is_numeric_dtype(col)
        and not pd.api.types.is_bool_dtype(col)
        and not isinstance(col.dtype, pd.CategoricalDtype)
    )


def enumerate_pairs(from_, to, all_types):
    """Every ordered (from, to) pair, from-major, as spicyR's enumerate_pairs(family = "binomial")."""
    if isinstance(from_, str) and isinstance(to, str):
        return [(from_, to)]
    ft = list(dict.fromkeys(all_types if from_ is None else ([from_] if isinstance(from_, str) else from_)))
    tt = list(dict.fromkeys(all_types if to is None else ([to] if isinstance(to, str) else to)))
    return [(f, t) for f in ft for t in tt]


# cells per batch of whole images in cell_stream(), per thread: the coordinates read at a time stay small
BATCH_CELLS = 1 << 21


@dataclass
class Context:
    source: object  # the cells (a _source.FrameSource or ZarrSource): codes, per-image columns, coordinates
    image_labels: list
    n_images: int
    unit_labels: list
    image_unit: np.ndarray
    first: np.ndarray  # first row of each image (sorted order)
    type_labels: list
    counts: np.ndarray
    image_map: np.ndarray  # image (sorted order) of each image code; -1 if absent
    type_map: np.ndarray  # cell type of each type code, the last entry for a missing type
    image_rows: np.ndarray | None  # per image (sorted order): its rows [start, end) when its cells are contiguous
    image_order: np.ndarray  # images in order of their first row
    data: _core.Dataset | None = None
    levels: list | None = None
    image_group: np.ndarray | None = None
    # a continuous condition (a number with more than two values): its value per image (NaN where missing)
    continuous: bool = False
    x: np.ndarray | None = None
    images: pd.DataFrame | None = None  # one row per image (index: image IDs) for columns not in the cell table
    ord: np.ndarray | None = None  # the Dataset's rows (ctx.data), as rows of the cells
    cells_per_image: np.ndarray | None = None  # soft membership: each image's number of cells (counts are weights)
    # the allocation self-pair variance with a radius: "sampled" (the default), "exact", "geometricSampled" or
    # "geometric", and the cells sampled per image (spicy()'s self_variance and self_variance_cells)
    self_var: tuple = ("sampled", 50)
    # more than two conditions: the level of the overall test at which pairs are called for follow-up comparisons
    alpha: float = 0.05

    def has(self, name) -> bool:
        return self.source.has(name) or (self.images is not None and name in self.images.columns)

    def per_image(self, name) -> pd.Series:
        """A column's value in each image (its first cell), or from the per-image table."""
        if self.source.has(name):
            return self.source.at_rows(name, self.first)
        return self.images[name].reset_index(drop=True)

    def pheno(self, names) -> pd.DataFrame:
        """One row per image (sorted order) with the columns `names`."""
        return pd.DataFrame({c: self.per_image(c) for c in dict.fromkeys(names)}, index=range(self.n_images))


def _image_table(image_info, image_labels, source=None, image_id=None):
    """The per-image table, one row per image in the analysis's order.

    Image IDs are its ``image_id`` column, or else its index. Every image needs a row, and every row an image.
    """
    if image_info is None:
        return None
    if isinstance(image_info, str):
        tables = getattr(source, "root", None)
        if tables is not None and "tables" in tables and image_info in tables["tables"]:
            import anndata as ad

            image_info = ad.io.read_elem(tables["tables"][image_info]["obs"])
        else:
            raise ValueError(f"no per-image table '{image_info}'.")
    if type(image_info).__name__ == "AnnData":
        image_info = image_info.obs
    if not isinstance(image_info, pd.DataFrame):
        raise TypeError("`image_info` must be a DataFrame with one row per image (index: the image IDs).")
    ids = image_info[image_id] if image_id is not None and image_id in image_info.columns else image_info.index
    key = as_str(pd.Series(np.asarray(ids)))
    if key.duplicated().any():
        raise ValueError("`image_info` has more than one row for an image.")
    unknown = [k for k in key if k not in set(image_labels)]
    if unknown:
        raise ValueError(f"images in `image_info` not found among the cells: {unknown[:5]}")
    pos = pd.Index(key.to_numpy())
    idx = pos.get_indexer(image_labels)
    if (idx < 0).any():
        miss = [image_labels[i] for i in np.flatnonzero(idx < 0)[:5]]
        raise ValueError(f"images missing from `image_info`: {miss}")
    return image_info.iloc[idx].reset_index(drop=True)


def _values(ctx, name, first_row_code):
    """A per-image column at the images' first rows, and the column over all cells when it varies within images.

    Returns (per-image values, all values): all values is the per-image values when the column is constant within
    images (then the values present are those of the images' first rows), so the whole column is read only otherwise.
    """
    if not ctx.source.has(name):
        v = ctx.per_image(name)
        return v, v, None
    v = ctx.per_image(name)
    if ctx.source.constant_within(name, first_row_code):
        return v, v, None
    full = ctx.source.column(name)
    return v, full, ctx.image_map[ctx.source.image_codes]


def cell_context(
    cells, condition, subject, ref=None, survival=False, dataset=False, image_info=None, by_image=True, image_id=None
) -> Context:
    """Image-level layout shared by every analysis of a data set.

    Integer codes for images (in the C-locale order of their IDs), types and units (patients), the per-image
    condition, and the cells per image and type. The cells stay in their source, in input order, with no sorted
    copy: one pass gives the cells and the first row of every (image, type), and the neighbour sums are taken image
    by image (cell_stream()). The whole-data Dataset (ctx.data, for the label-clustering factor) is built only with
    ``dataset=True``. Cell types are in order of first appearance; by_image=True: with the cells sorted stably by
    image in order of first appearance (as format_data() sorts them), else in row order. `cells` is a source
    (_source.cell_source()) or a DataFrame with columns imageID, cellType, x and y.
    """
    src = (
        cells
        if hasattr(cells, "image_codes")
        else _source.FrameSource(cells, "imageID", "cellType", cells["x"], cells["y"])
    )
    n_icodes, n_tcodes = len(src.image_labels), len(src.type_labels)
    lay = _core.cell_layout(src.image_codes, n_icodes, src.type_codes, n_tcodes)
    cnt, frs = lay["counts"], lay["first"]
    n_code = cnt.sum(axis=1)
    present = np.flatnonzero(n_code > 0)
    image_labels = sorted(src.image_labels[c] for c in present)  # C-locale (code point) order, as spicyR
    n_images = len(image_labels)
    code_pos = {s: c for c, s in enumerate(src.image_labels)}
    code_of = np.array([code_pos[s] for s in image_labels], dtype=np.int64)
    image_map = np.full(n_icodes, -1, dtype=np.int32)
    image_map[code_of] = np.arange(n_images, dtype=np.int32)
    first_row_code = np.where(frs >= 0, frs, np.iinfo(np.int64).max).min(axis=1)
    first_row_code[n_code == 0] = -1
    first = first_row_code[code_of]
    last = lay["last"][code_of]
    n_img = n_code[code_of]
    contiguous = bool(np.all(last - first + 1 == n_img))
    image_rows = np.column_stack([first, last + 1]) if contiguous else None
    image_order = np.argsort(first, kind="stable")  # images in order of first appearance

    ctx = Context(
        source=src,
        image_labels=image_labels,
        n_images=n_images,
        unit_labels=list(image_labels),
        image_unit=np.arange(n_images),
        first=first,
        type_labels=[],
        counts=np.zeros((n_images, 0)),
        image_map=image_map,
        type_map=np.zeros(0, np.int32),
        image_rows=image_rows,
        image_order=image_order,
    )
    ctx.images = _image_table(image_info, image_labels, src, image_id)

    # units: patients if `subject` maps several images to one patient, else images
    if subject is not None:
        if not ctx.has(subject):
            raise ValueError("`subject` column not found.")
        sv, sv_all, _ = _values(ctx, subject, first_row_code)
        if as_str(sv_all).nunique(dropna=False) != n_images:
            # in order of first appearance; images with no subject are one patient (as R's unique()), whatever the
            # pandas version's missing values
            codes, uniques = pd.factorize(
                pd.Series(as_str(sv).to_numpy(), dtype=object), sort=False, use_na_sentinel=False
            )
            ctx.unit_labels = list(uniques)
            ctx.image_unit = codes.astype(int)

    if condition is not None and not survival:
        cv, cv_all, img_of_row = _values(ctx, condition, first_row_code)
        levels = condition_levels(cv_all)
        if _is_number(cv_all) and len(levels) > 2:
            # a number with more than two values is continuous: every image with a value is in group 0
            if ref is not None:
                raise ValueError(
                    f"`ref` is for a condition with groups; '{condition}' is continuous (a number with more than two "
                    "values). Make it categorical to compare its values as groups."
                )
            if img_of_row is not None:
                per_image = pd.Series(np.asarray(cv_all, dtype=float)).groupby(img_of_row).nunique()
                if (per_image > 1).any():
                    raise ValueError(f"'{condition}' must be constant within each image.")
            ctx.continuous = True
            ctx.x = np.asarray(pd.to_numeric(cv), dtype=float)
            ctx.image_group = np.where(np.isnan(ctx.x), -1, 0)
            if (pd.Series(ctx.x).groupby(ctx.image_unit).nunique() > 1).any():
                raise ValueError(f"each subject must have a single value of '{condition}'. {_REPEATED_SAMPLES}")
            levels = None
        elif len(levels) < 2:
            raise ValueError(f"`condition` needs at least two levels; found {len(levels)}.")
        if ref is not None:
            if str(ref) not in levels:
                raise ValueError("`ref` is not a level of `condition`.")
            levels = [str(ref)] + [l for l in levels if l != str(ref)]
    if condition is not None and not survival and not ctx.continuous:
        if img_of_row is not None:
            per_image = pd.Series(as_str(cv_all).to_numpy()).groupby(img_of_row).nunique()
            if (per_image > 1).any():
                raise ValueError(f"'{condition}' must be constant within each image.")
        li = {l: i for i, l in enumerate(levels)}
        ctx.levels = levels
        # an image with a missing condition gets -1: the tests leave it out
        ctx.image_group = np.array([li.get(c, -1) for c in as_str(cv).to_numpy()], dtype=int)
        if (pd.Series(ctx.image_group).groupby(ctx.image_unit).nunique() > 1).any():
            raise ValueError(f"each subject must belong to a single '{condition}' level. {_REPEATED_SAMPLES}")

    # cell types present (the last column of the layout is a missing type), by first appearance
    tcol = np.flatnonzero(cnt.sum(axis=0) > 0)
    if by_image:
        rank = np.empty(n_icodes, dtype=np.int64)
        rank[code_of[image_order]] = np.arange(n_images)
        keys = []
        for t in tcol:
            codes_t = present[cnt[present, t] > 0]
            c = codes_t[np.argmin(rank[codes_t])]
            keys.append((rank[c], frs[c, t]))
    else:
        keys = [(frs[cnt[:, t] > 0, t].min(),) for t in tcol]
    tcol = tcol[sorted(range(len(tcol)), key=lambda i: keys[i])]
    ctx.type_labels = [src.type_labels[t] if t < n_tcodes else np.nan for t in tcol]
    ctx.type_map = np.full(n_tcodes + 1, -1, dtype=np.int32)
    ctx.type_map[tcol] = np.arange(len(tcol), dtype=np.int32)
    ctx.counts = cnt[np.ix_(code_of, tcol)].astype(float)
    if dataset:
        order = np.argsort(image_map[src.image_codes], kind="stable")  # cells sorted (stably) by image
        x, y = src.coords(order)
        tc = src.type_codes[order].astype(np.int64)
        tc[tc < 0] = n_tcodes
        ctx.ord = order
        offsets = np.concatenate([[0], np.cumsum(ctx.counts.sum(axis=1))]).astype(np.int32)
        ctx.data = _core.Dataset(
            np.asarray(x, float), np.asarray(y, float), ctx.type_map[tc], offsets, len(ctx.type_labels)
        )
    return ctx


def _batches(ctx, budget):
    """Batches of whole images of about `budget` cells (one image at least).

    Contiguous images (each image's cells in one run of rows) are taken in row order and read as one slice of rows;
    otherwise images are taken in sorted order and their rows found with one pass over the image codes.
    """
    n_img = ctx.counts.sum(axis=1)
    out, cur, n = [], [], 0
    order = ctx.image_order if ctx.image_rows is not None else np.arange(ctx.n_images)
    for i in order:
        if cur and n + n_img[i] > budget:
            out.append(cur)
            cur, n = [], 0
        cur.append(int(i))
        n += n_img[i]
    if cur:
        out.append(cur)
    return out


def _batch_rows(ctx, images):
    if ctx.image_rows is not None:
        return slice(int(ctx.image_rows[images[0], 0]), int(ctx.image_rows[images[-1], 1]))
    keep = np.zeros(len(ctx.image_map), dtype=bool)
    keep[np.isin(ctx.image_map, images)] = True
    return _core.rows_of_images(ctx.source.image_codes, keep)


_SELF_VAR = ("exact", "geometric", "sampled", "geometricSampled")


def _self_var_args(ctx: Context) -> tuple:
    """The core's code for ctx.self_var's method, and its number of sampled cells."""
    return _SELF_VAR.index(ctx.self_var[0]), int(ctx.self_var[1])


def cell_stream(ctx: Context, radii=None, k=None, allocation=True, n_threads=1, batch_cells=None) -> list:
    """The neighbour totals of every radius (or of k), image by image from the cells' source.

    One element per radius (one for kNN): (any, self_expected, self_var) or (totals, sq, self_var), exactly as the
    whole-data Dataset gives them (self_var: the exact self-pair variances, Dataset.self_variances). Batches of whole images (about `batch_cells` cells per thread) are read one after another, the next
    while the core sums the current one; in the core each image runs in a Dataset of its own, the images shared among
    `n_threads` threads, so the results do not depend on the threads.
    """
    T = len(ctx.type_labels)
    knn = k is not None
    rad = np.zeros(0) if knn else np.asarray(np.atleast_1d(radii), float)
    K = 1 if knn else len(rad)
    out_a = [np.zeros(ctx.n_images * T * T) for _ in range(K)]
    out_b = [np.zeros(ctx.n_images * T * (1 if allocation else T)) for _ in range(K)]
    out_c = [np.zeros(ctx.n_images * T) for _ in range(K)]
    n_threads = max(1, int(n_threads))
    batches = _batches(ctx, (batch_cells or BATCH_CELLS) * n_threads)
    src = ctx.source

    def read(images):
        rows = _batch_rows(ctx, images)
        x, y = src.coords(rows)
        return x, y, np.ascontiguousarray(src.image_codes[rows]), np.ascontiguousarray(src.type_codes[rows])

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(1) as reader:
        ahead = reader.submit(read, batches[0])
        for i in range(len(batches)):
            x, y, im, ty = ahead.result()
            if i + 1 < len(batches):
                ahead = reader.submit(read, batches[i + 1])
            _core.stream_batch(
                x,
                y,
                im,
                ty,
                ctx.image_map,
                ctx.type_map,
                T,
                rad,
                int(k) if knn else 0,
                allocation,
                out_a,
                out_b,
                out_c,
                n_threads,
                *_self_var_args(ctx),
            )
            del x, y, im, ty
    return list(zip(out_a, out_b, out_c, strict=True))


@dataclass
class Graph:
    knn: bool
    effect: str
    psi: np.ndarray
    totals: np.ndarray | None = None
    sq: np.ndarray | None = None
    any: np.ndarray | None = None
    self_expected: np.ndarray | None = None
    self_var: np.ndarray | None = None
    image_heterogeneity: bool = False


def _graph(knn, effect, a, b, c):
    if effect in ("fraction", "allocation"):
        return Graph(knn, effect, np.zeros(0), any=a, self_expected=b, self_var=c)
    return Graph(knn, effect, np.zeros(0), totals=a, sq=b, self_var=c)


def cell_graphs_radii(ctx: Context, radii, effect: str = "fraction", n_threads=1) -> list:
    """Several radii from one neighbour search, image by image.

    One Graph per radius, each identical to cell_graph(ctx, pairs, r=radius, label_clustering=False, effect=effect).
    """
    return [
        _graph(False, effect, a, b, c)
        for a, b, c in cell_stream(
            ctx, radii=radii, allocation=effect in ("fraction", "allocation"), n_threads=n_threads
        )
    ]


def cell_graph(
    ctx: Context, pairs, r=None, k=None, label_clustering=True, window="convex", n_threads=1, effect="fraction"
) -> Graph:
    """Neighbour sums and the label-clustering factor at one radius (or k).

    effect "fraction": for every cell, whether it has any cell of each type among its neighbours; "count": how many.
    Without the label-clustering factor (as spicy()) the sums are taken image by image (cell_stream()); the factor
    needs the whole-data Dataset (ctx.data, from cell_context(dataset=True)).
    """
    knn = k is not None
    allocation = effect in ("fraction", "allocation")
    if not label_clustering:
        a, b, c = cell_stream(ctx, radii=None if knn else r, k=k, allocation=allocation, n_threads=n_threads)[0]
        return _graph(knn, effect, a, b, c)
    if ctx.data is None:
        raise ValueError("the label-clustering factor needs cell_context(dataset=True).")
    T = len(ctx.type_labels)
    if knn:
        ctx.data.build_knn(int(k), int(n_threads))
        scale = float(np.median(np.sqrt(k / (math.pi * ctx.counts.sum(axis=1) / ctx.data.image_areas(window)))))
        ctx.data.build_radius_index(scale)
        h = 2 * scale
    else:
        ctx.data.build_radius_index(float(r))
        h = 2 * float(r)
    sv = ctx.data.self_variances(knn, allocation, *_self_var_args(ctx))
    if allocation:
        g = _graph(knn, effect, ctx.data.pair_neighbour_any_totals(knn), ctx.data.self_any_expected(knn), sv)
    else:
        g = _graph(knn, effect, ctx.data.pair_neighbour_totals(knn), ctx.data.pair_neighbour_out_sq_totals(knn), sv)
    # psi of a `to` type is the median over every counted type (not only the requested pairs), so a pair's result
    # does not depend on which other pairs were asked for
    tos = list(dict.fromkeys(p[1] for p in pairs))
    f = np.array([ctx.type_labels.index(a) for t in tos for a in ctx.type_labels], dtype=np.int32)
    t = np.array([ctx.type_labels.index(t) for t in tos for _ in ctx.type_labels], dtype=np.int32)
    g.psi = _core.label_clustering_factor(ctx.data, f, t, ctx.counts, T, knn, h, allocation)
    return g


def cell_rows(ctx: Context, g: Graph, f: str, t: str) -> dict:
    T = len(ctx.type_labels)
    fc, tc = ctx.type_labels.index(f), ctx.type_labels.index(t)
    # images with a missing condition give no row: they play no part in the side, tau2_image or the test
    ig = None if ctx.image_group is None else np.asarray(ctx.image_group, dtype=np.int32)
    if g.effect in ("fraction", "allocation"):
        rows = _core.allocation_image_rows(g.any, g.self_expected, ctx.counts, T, fc, tc, g.psi, g.self_var, ig)
    else:
        rows = _core.excess_image_rows(g.totals, g.sq, ctx.counts, T, fc, tc, g.knn, g.psi, g.self_var, ig)
    rows["unit"] = ctx.image_unit[rows["img"]].astype(np.int32)
    if ctx.image_group is not None:
        rows["group"] = ctx.image_group[rows["img"]].astype(np.int32)
    side = None
    if g.effect in ("fraction", "allocation"):
        # the pair's side, chosen in the core from the images (attraction scales by 1 - q, avoidance by q)
        side = "avoid" if float(np.sum(rows["O"] - rows["E"])) < 0 else "attract"
    if g.image_heterogeneity:
        rows = cell_image_effect(ctx, rows)
    if side is not None:
        rows["side"] = side
    return rows


def cell_image_effect(ctx: Context, rows: dict) -> dict:
    """The image random effect of a pair's rows (cell_rows() and cell_weighted()).

    Each row becomes its effect (O - E) / n with variance v / n^2 + tau2_image (Paule-Mandel within patients),
    keeping the unit, the condition, ``tau2_image`` and the rows' sampling variance ``s2`` (for an adjusted design's
    B2). With more than two conditions the raw rows go along (``raw``) for the follow-up comparisons, which estimate
    their own between-image variance.
    """
    if not len(rows["O"]):
        return rows
    h = _core.image_heterogeneity_rows(rows, rows["unit"])
    for key in ("unit", "group"):
        if key in rows:
            h[key] = rows[key]
    if ctx.levels is not None and len(ctx.levels) > 2 and not ctx.continuous:
        h["raw"] = rows
    return h


def is_weight_vector(weights) -> bool:
    """Whether cell weights are a 1-D array (one weight per cell for its own cell type) rather than a matrix."""
    import scipy.sparse as sp

    return not isinstance(weights, pd.DataFrame) and not sp.issparse(weights) and np.ndim(weights) == 1


def membership(weights, n_cells, labels=None, type_codes=None, type_labels=None, code_labels=None):
    """Soft cell type membership as a CSR matrix (cells x labels, explicit zeros removed) and its labels.

    ``weights`` is a DataFrame (its columns are the labels), or a numpy array or scipy sparse matrix with ``labels``,
    with one row per cell; or a 1-D array (numpy array, list or pandas Series) with one weight per cell for its own
    cell type, which gives the cells x cell types matrix with each cell's weight in its type's column. The labels are
    then ``type_labels`` (the cell types in the order of the hard-label path), and ``type_codes`` and ``code_labels``
    give each cell's type (code -1 is missing: such a cell has no weight). Weights are in [0, 1], as spicyR's
    ``.membership()``.
    """
    import scipy.sparse as sp

    if is_weight_vector(weights):
        w = np.asarray(weights.to_numpy() if isinstance(weights, pd.Series) else weights)
        if not (np.issubdtype(w.dtype, np.number) or w.dtype == bool):
            raise ValueError("`cell_weights` must be numeric.")
        w = w.astype(float)
        if len(w) != n_cells:
            raise ValueError(
                f"`cell_weights` has {len(w)} values but there are {n_cells} cells (one per cell, in the order of "
                "`cells`)."
            )
        if not np.all(np.isfinite(w)) or np.any(w < 0) or np.any(w > 1):
            raise ValueError("`cell_weights` must be between 0 and 1, with no missing values.")
        labels = [str(v) for v in type_labels if not (isinstance(v, float) and np.isnan(v))]
        pos = {v: i for i, v in enumerate(labels)}
        col_of_code = np.array([pos.get(str(v), -1) for v in code_labels] + [-1], dtype=np.int64)
        j = col_of_code[np.asarray(type_codes, dtype=np.int64)]  # code -1 picks the trailing -1
        keep = (j >= 0) & (w != 0)
        m = sp.csr_matrix((w[keep], (np.flatnonzero(keep), j[keep])), shape=(n_cells, len(labels)))
        m.sort_indices()
        return m, labels
    if isinstance(weights, pd.DataFrame):
        if labels is None:
            labels = list(weights.columns)
        weights = weights.to_numpy()
    if labels is None:
        raise ValueError("`cell_weights` needs labels: a DataFrame's columns, or `weight_labels`.")
    labels = [str(v) for v in labels]
    if len(set(labels)) != len(labels) or any(v == "" for v in labels):
        raise ValueError("`cell_weights` needs unique, non-empty labels.")
    if sp.issparse(weights):
        m = sp.csr_matrix(weights, dtype=float)
    else:
        a = np.asarray(weights)
        if a.ndim != 2 or not (np.issubdtype(a.dtype, np.number) or a.dtype == bool):
            raise ValueError("`cell_weights` must be a numeric 2-d array, DataFrame or scipy sparse matrix.")
        m = sp.csr_matrix(a.astype(float))
    if m.shape[1] != len(labels):
        raise ValueError(f"`cell_weights` has {m.shape[1]} columns but {len(labels)} labels.")
    if m.shape[0] != n_cells:
        raise ValueError(
            f"`cell_weights` has {m.shape[0]} rows but there are {n_cells} cells "
            "(one row per cell, in the order of `cells`)."
        )
    m.eliminate_zeros()
    m.sort_indices()
    if not np.all(np.isfinite(m.data)) or np.any(m.data < 0) or np.any(m.data > 1):
        raise ValueError("`cell_weights` must be between 0 and 1, with no missing values.")
    return m, labels


def weighted_context(ctx: Context, memb, labels) -> Context:
    """The context of the tests with soft membership.

    Counts are each label's summed weight per image (for the abundance share), over the image's number of cells
    (labels may overlap).
    """
    coo = memb.tocoo()
    img = ctx.image_map[ctx.source.image_codes][coo.row]
    counts = np.zeros((ctx.n_images, len(labels)))
    np.add.at(counts, (img, coo.col), coo.data)
    return replace(ctx, counts=counts, type_labels=list(labels), cells_per_image=ctx.counts.sum(axis=1))


def cell_weighted(
    ctx, memb, labels, pairs, r, effect, variance, adjust, Z_extra, extra_names=(), survival_test=None
) -> dict:
    """spicy() with soft cell type membership (cell_weights).

    For each ``from`` label, one neighbour pass gives the weighted random-labelling sums of every ``to`` label
    (Dataset.weighted_excess_sums); each pair's image rows then go through the side, the image random effect and the
    test as cell_pair_test() takes them for cell types. With 0/1 weights the results are those of the cell types. The
    null shuffles the ``to`` weights over the candidates (the cells whose ``from`` weight is below 1). A label with
    itself, and a pair where some ``to`` cells have ``from`` weight 1 (a group and one of its subtypes), are instead
    tested under random labelling of all the image's cells, each cell keeping its pair of weights: allocation with 0/1
    weights by Dataset.overlap_moments (a self-pair of a cell type then gives the cell-type self-pair), every other
    case by Dataset.overlap_soft_rows. ``survival_test(wctx, rows, f, t)``, if given, replaces the condition test.
    """
    allocation = effect in ("fraction", "allocation")
    ctx.data.build_radius_index(float(r))
    K = len(labels)
    rows_in_order = memb[ctx.ord]
    ptr = rows_in_order.indptr.astype(np.int32)
    lab = rows_in_order.indices.astype(np.int32)
    w = rows_in_order.data.astype(float)
    ov = membership_overlap(memb, labels, pairs)
    pairs = [p for p in pairs if p[0] != p[1] or ov["relabel"][(labels.index(p[0]), labels.index(p[1]))]]
    if not pairs:
        raise ValueError("with `cell_weights`, `from_` and `to` must give at least one pair that can be tested.")
    from_ = [p[0] for p in pairs]
    to = [p[1] for p in pairs]
    relabel = [ov["relabel"][(labels.index(f), labels.index(t))] for f, t in pairs]
    # 0/1 weights with the allocation effect: the moments from the counts alone
    counts = [
        rl and allocation and ov["binary"][labels.index(f)] and ov["binary"][labels.index(t)]
        for rl, f, t in zip(relabel, from_, to, strict=True)
    ]
    mom = None
    if any(counts):
        mom = overlap_moments(
            ctx,
            memb,
            labels,
            ov,
            [f for f, c in zip(from_, counts, strict=True) if c],
            [t for t, c in zip(to, counts, strict=True) if c],
        )
    wctx = weighted_context(ctx, memb, labels)
    ig = None if ctx.image_group is None else np.asarray(ctx.image_group, dtype=np.int32)
    fits = [None] * len(pairs)

    def weights_of(j):
        return memb[:, j].toarray().ravel()[ctx.ord]

    for f in dict.fromkeys(from_):
        jf = labels.index(f)
        a = weights_of(jf)
        mine = [k for k, g in enumerate(from_) if g == f]
        sums = ctx.data.weighted_excess_sums(a, ptr, lab, w, K, allocation)
        all_sums = None
        if any(counts[k] for k in mine):
            all_sums = ctx.data.weighted_score_sums(a, ptr, lab, w, K, allocation).reshape(ctx.n_images, K)
        # the other relabelled pairs of this `from` label in one pass over each image's graph
        soft = [k for k in mine if relabel[k] and not counts[k]]
        S = None
        if soft:
            b = np.concatenate([weights_of(labels.index(to[k])) for k in soft])
            S = ctx.data.overlap_soft_rows(a, b, len(soft), allocation, exact=ctx.self_var[0] == "exact").reshape(
                ctx.n_images, len(soft), 4
            )
        for k in mine:
            t = to[k]
            if counts[k]:
                q = sum(counts[: k + 1]) - 1
                rows = overlap_rows(all_sums[:, labels.index(t)], mom["E"][q], mom["V"][q], mom["nT"][q], ig, True)
            elif relabel[k]:
                s = S[:, soft.index(k), :]
                rows = overlap_rows(s[:, 0], s[:, 1], s[:, 2], s[:, 3], ig, allocation)
            else:
                rows = _core.weighted_image_rows(sums, K, labels.index(t), allocation, ig)
            rows["unit"] = ctx.image_unit[rows["img"]].astype(np.int32)
            if ctx.image_group is not None:
                rows["group"] = ctx.image_group[rows["img"]].astype(np.int32)
            side = None
            if allocation:
                side = "avoid" if float(np.sum(rows["O"] - rows["E"])) < 0 else "attract"
            rows = cell_image_effect(ctx, rows)
            if side is not None:
                rows["side"] = side
            if survival_test is not None:
                fits[k] = survival_test(wctx, rows, f, t)
            else:
                fits[k] = cell_rows_test(wctx, rows, f, t, True, variance, adjust, Z_extra, extra_names)
    return {"fits": fits}


def membership_overlap(memb, labels, pairs) -> dict:
    """Labels with 0/1 weights only (binary), the cells of each label, and which requested pairs are relabelled.

    A pair (by label index) is tested under random labelling of all the cells (relabel) when it is a label with cells
    paired with itself, or when some ``to`` cells have ``from`` weight 1 (they are not candidates of the shuffle of the
    ``to`` weights).
    """
    K = len(labels)
    csc = memb.tocsc()
    csc.sort_indices()
    cells_of = [csc.indices[csc.indptr[j] : csc.indptr[j + 1]] for j in range(K)]
    full_of = [c[csc.data[csc.indptr[j] : csc.indptr[j + 1]] == 1] for j, c in enumerate(cells_of)]
    binary = [bool(np.all(csc.data[csc.indptr[j] : csc.indptr[j + 1]] == 1)) for j in range(K)]
    jf = [labels.index(p[0]) for p in pairs]
    jt = [labels.index(p[1]) for p in pairs]
    relabel = {}
    for a in dict.fromkeys(jf):
        mark = np.zeros(memb.shape[0], dtype=bool)
        mark[full_of[a]] = True
        for b in dict.fromkeys(t for f, t in zip(jf, jt, strict=True) if f == a):
            relabel[(a, b)] = len(cells_of[a]) > 0 if a == b else bool(np.any(mark[cells_of[b]]))
    return {"binary": binary, "cells_of": cells_of, "relabel": relabel}


def overlap_moments(ctx, memb, labels, ov, from_, to) -> dict:
    """Random-labelling moments (Dataset.overlap_moments) of 0/1 labels that share cells, pairs x images.

    Self-pairs take spicy()'s ``self_variance``. Also returns ``nT``, each image's number of ``to`` cells.
    """
    jf = [labels.index(f) for f in from_]
    jt = [labels.index(t) for t in to]
    img = ctx.image_map[ctx.source.image_codes]
    P, n = len(jf), ctx.n_images

    def tab(cells):
        i = img[cells]
        return np.bincount(i[i >= 0], minlength=n).astype(float)

    nF, nT, nFT = np.zeros((P, n)), np.zeros((P, n)), np.zeros((P, n))
    for q in range(P):
        cf, ct = ov["cells_of"][jf[q]], ov["cells_of"][jt[q]]
        mark = np.zeros(memb.shape[0], dtype=bool)
        mark[cf] = True
        nF[q], nT[q], nFT[q] = tab(cf), tab(ct), tab(ct[mark[ct]])
    self = np.array([a == b for a, b in zip(jf, jt, strict=True)], dtype=np.int32)
    # image-major (img * P + q), as the core takes them
    E, V = ctx.data.overlap_moments(nF.T.ravel(), nT.T.ravel(), nFT.T.ravel(), self, *_self_var_args(ctx))
    return {"E": E.reshape(n, P).T, "V": V.reshape(n, P).T, "nT": nT}


def overlap_rows(O, E, v, nB, image_group, allocation) -> dict:
    """The image rows of a pair tested under random labelling of all the cells (as _core.weighted_image_rows).

    O over all the image's cells, its mean E and variance v, n the summed ``to`` weight; with allocation, the side and
    room guard as _core.allocation_image_rows.
    """
    keep = (nB > 0) & (v > 0)
    if image_group is not None:
        keep &= image_group >= 0
    d = {
        "img": np.flatnonzero(keep).astype(np.int32),
        "O": np.asarray(O[keep], dtype=float),
        "E": np.asarray(E[keep], dtype=float),
        "n": np.asarray(nB[keep], dtype=float),
        "v": np.asarray(v[keep], dtype=float),
    }
    if not allocation:
        return d
    avoid = float(np.sum(d["O"] - d["E"])) < 0
    d["n"] = d["E"].copy() if avoid else d["n"] - d["E"]
    room = d["n"] >= 1
    return {k: x[room] for k, x in d.items()}


def _subset_rows(rows, keep) -> dict:
    return {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in rows.items() if k != "raw"}


def add_side(row: dict, o: dict) -> dict:
    """Add the allocation side and the between-image variance of a fit to its table row.

    The image variance is that of the main test: B2's in an adjusted design with an image-level column, else the
    rows'.
    """
    rows = o.get("rows")
    if rows is not None and "side" in rows:
        row["side"] = rows["side"]
    if o.get("tau2_image") is not None:
        row["tau2_image"] = o["tau2_image"]
    elif rows is not None and "tau2_image" in rows:
        row["tau2_image"] = rows["tau2_image"]
    return row


def _share(ctx, rows, f):
    """The log share of the counted type in each image row (the abundance covariate)."""
    i = rows["img"]
    total = ctx.counts.sum(axis=1) if ctx.cells_per_image is None else ctx.cells_per_image
    return np.log(np.maximum(ctx.counts[i, ctx.type_labels.index(f)], 0.5) / total[i])


def _design(ctx, rows, f, adjust, Z_extra, extra_names):
    """The design of the main test.

    One indicator per condition, then the centred log share of the counted type (adjust) and the centred
    covariates. Images with a missing condition or covariate are left out, as the unadjusted test leaves out
    images with a missing condition. None when there is nothing to adjust for.
    """
    cols, names = [], []
    keep = rows["group"] >= 0 if "group" in rows else np.ones(len(rows["img"]), dtype=bool)
    if adjust:
        s = _share(ctx, rows, f)
        if keep.sum() > 1 and np.var(s[keep], ddof=1) > 0:
            cols.append(s[:, None])
            names.append("abundance")
    if Z_extra is not None:
        ze = Z_extra[rows["img"], :]
        keep = keep & np.all(np.isfinite(ze), axis=1)
        cols.append(ze)
        names += list(extra_names)
    if not cols:
        return None
    X = np.column_stack(cols)[keep]
    X = X - X.mean(axis=0)
    rw = _subset_rows(rows, keep)
    Zg = _condition_block(ctx, rw)
    parts = (["abundance"] if "abundance" in names[:1] else []) + (["covariates"] if Z_extra is not None else [])
    return {"rows": rw, "Z": np.column_stack([Zg, X]), "extra": names, "adjusted_for": "+".join(parts)}


def _condition_block(ctx, rows):
    """The condition's columns of a design.

    One indicator per level, or for a continuous condition the intercept and the condition centred over these rows
    (the intercept is then the excess at the condition's mean).
    """
    if ctx.continuous:
        x = ctx.x[rows["img"]]
        return np.column_stack([np.ones(len(x)), x - x.mean()])
    return (rows["group"][:, None] == np.arange(len(ctx.levels))[None, :]).astype(float)


def _adjusted(d, G, frailty):
    """The variance components of the adjusted design (the core's adjusted_design).

    When every added column is constant within patients, tau2 is re-estimated under the design (exact Paule-Mandel;
    tau2 = -1). When one varies between a patient's images: the image variance is re-estimated within patients after
    the image-level columns (B2, from the rows' s2), each such column gets a second column, its average over the
    patient's images (its own coefficient is then the within-patient slope), and tau2 is Paule-Mandel on the patient
    summaries. G: the condition's columns (first in d["Z"]). Adds to d q_added (its columns before any mean column),
    tau2 and, for rows with the image random effect, omega2; the rows and Z become those of the fit.
    """
    d = dict(d, q_added=d["Z"].shape[1], omega2=None)
    rows = d["rows"]
    Z = np.ascontiguousarray(d["Z"], dtype=float)
    a = _core.adjusted_design(rows, rows["unit"], Z.ravel(), Z.shape[1], int(G), bool(frailty))
    if not a["image_level"]:
        d["tau2"] = -1.0 if frailty else 0.0
        return d
    if "s2" in rows:  # (rows without the image random effect have none)
        d["omega2"] = a["omega2"]
    new = a["rows"]
    new["unit"] = rows["unit"]
    if "group" in rows:
        new["group"] = rows["group"]
    d.update(rows=new, Z=np.asarray(a["Z"]), tau2=a["tau2"])
    return d


def _contrasts(G, q, d=None):
    """The level differences, then one row per added column (its effect); zero columns for d's patient-mean columns."""
    C = np.zeros((G - 1 + q - G, q))
    for l in range(1, G):
        C[l - 1, 0], C[l - 1, l] = -1.0, 1.0
    for j in range(q - G):
        C[G - 1 + j, G + j] = 1.0
    return _pad(C, d)


def _pad(C, d=None):
    """Zero columns for the patient-mean columns of an adjusted design d (none when there are none)."""
    if d is None or d["Z"].shape[1] == C.shape[1]:
        return C
    return np.hstack([C, np.zeros((C.shape[0], d["Z"].shape[1] - C.shape[1]))])


def _design_tests(rows, m, Z, C, tau2, hk, n_groups=0):
    return _core.design_tests(rows, rows["unit"], m, Z, C, C.shape[0], tau2, hk, n_groups)


def _joint_test(rows, Z, C, tau2, hk):
    """The joint test of the rows of C (CR2 Wald, HTZ F; Hartung-Knapp floored at CR2)."""
    return _core.design_joint_test(rows, rows["unit"], Z, C, C.shape[0], tau2, hk)


def _rules(rows) -> dict:
    """The rules of the condition test for these rows' effect (the core's test_rules).

    Allocation (rows with a side), or the count effect: the pooled dispersion (off), and the minimum effective number of
    patients per condition.
    """
    return _core.test_rules("side" in rows)


def _few_effective(n_eff, m, rules) -> bool:
    """True when a condition's effective patients n_eff fall below min(3, m_g / 2), m_g its patients with rows."""
    m = np.asarray(m, dtype=float)
    return bool((np.asarray(n_eff, dtype=float) < np.minimum(rules["min_n_eff"], m / 2)).any())


def _too_few_df(df, rules) -> bool:
    """True when a test's Satterthwaite df are below the core's minimum (1) or not finite: not tested ("too_few_df")."""
    df = np.atleast_1d(np.asarray(df, dtype=float))
    return bool((~np.isfinite(df) | (df < rules["min_df"])).any())


def _no_information(rows, G) -> bool:
    """Allocation (rows with a side): whether a condition (of G) has no informative patient.

    An informative patient has at least one image whose effect (O - E) / n is not exactly -1 or +1, the bounds of the
    fraction.
    """
    if "side" not in rows or "group" not in rows:
        return False
    return bool((np.asarray(_core.informative_units(rows, rows["unit"], rows["group"], G)) == 0).any())


def cell_pair_test(ctx, g, f, t, frailty, variance, adjust, Z_extra=None, extra_names=()) -> dict:
    return cell_rows_test(ctx, cell_rows(ctx, g, f, t), f, t, frailty, variance, adjust, Z_extra, extra_names)


def cell_rows_test(ctx, rows, f, t, frailty, variance, adjust, Z_extra=None, extra_names=()) -> dict:
    """The test of one pair on given image rows."""
    if ctx.continuous:
        return cell_pair_test_continuous(ctx, rows, f, t, frailty, variance, adjust, Z_extra, extra_names)
    if len(ctx.levels) > 2:
        return cell_pair_test_levels(ctx, rows, f, t, frailty, variance, adjust, Z_extra, extra_names)
    m = len(ctx.unit_labels)
    rules = _rules(rows)
    r = _core.excess_test(rows, rows["unit"], rows["group"], m, frailty, variance, rules["pooled_dispersion"])
    out = {
        "from": f,
        "to": t,
        "ok": r["ok"],
        "reason": r["reason"],
        "rows": rows,
        "test": r,
        "unadjusted": r,
        "adjusted_for": "none",
    }
    if not r["ok"]:
        return out
    # not tested (as the core's pair_tests): allocation, a condition with no informative patient (every image at -1 or
    # +1, the bounds of the fraction; its CR2 variance is exactly 0); then a condition whose effective patients fall
    # below min(3, m_g / 2), m_g its patients with rows (its mean rests on a few of them)
    skip = None
    if r["se"] > 0 and _no_information(rows, 2):
        skip = "no_information"
    elif rules["min_effective_units"] and r["se"] > 0 and _few_effective(r["n_eff"], r["n_units"], rules):
        skip = "few_effective_units"
    elif r["se"] > 0 and _too_few_df(r["df"], rules):
        skip = "too_few_df"
    if skip is not None:
        out["test"] = dict(r, p=np.nan)
        out["unadjusted"] = out["test"]
    out["not_tested"] = skip if skip is not None else ("no_variation" if not r["se"] > 0 else None)
    d = _design(ctx, rows, f, adjust, Z_extra, extra_names)
    if d is None:
        return out
    if skip is not None:
        out["adjusted_for"] = f"none ({skip})"
        return out
    # no variation (the unadjusted test is 0 / 0): an adjusted design would only fit rounding noise; not tested
    if not r["se"] > 0:
        out["test"] = dict(r, p=np.nan)
        out["adjusted_for"] = "none (no_variation)"
        return out
    d = _adjusted(d, 2, frailty)
    a = _design_tests(
        d["rows"],
        m,
        d["Z"],
        _contrasts(2, d["q_added"], d),
        d["tau2"],
        variance == "hartung_knapp",
        2 if rules["pooled_dispersion"] else 0,
    )
    # a design that is not of full rank (e.g. a covariate confounded with the condition): the unadjusted test
    if not a[0]["ok"]:
        out["adjusted_for"] = f"none ({a[0]['reason']})"
        return out
    x = a[0]
    if _too_few_df(x["df"], rules):  # the adjusted design's df are too few: not tested
        out["test"] = dict(out["test"], p=np.nan)
        out["unadjusted"] = dict(out["unadjusted"], p=np.nan)
        out["not_tested"] = "too_few_df"
        out["adjusted_for"] = "none (too_few_df)"
        return out
    out["test"] = {
        "coef_ref": x["theta"][0],
        "coef_comp": x["theta"][1],
        "difference": x["estimate"],
        "se": x["se"],
        "df": x["df"],
        "p": x["p"],
        "tau2": x["tau2"],
        "influence": x["influence"],
    }
    out["effects"] = dict(zip(d["extra"], a[1:], strict=True))
    out["adjusted_for"] = d["adjusted_for"]
    out["tau2_image"] = d["omega2"]
    return out


def cell_pair_test_levels(ctx, rows, f, t, frailty, variance, adjust, Z_extra, extra_names) -> dict:
    """More than two conditions: each level tested against the reference (the first level).

    One design with an indicator per level, with the same adjustments as for two conditions.
    """
    G = len(ctx.levels)
    m = len(ctx.unit_labels)
    hk = variance == "hartung_knapp"
    rules = _rules(rows)
    ng = G if rules["pooled_dispersion"] else 0
    out = {"from": f, "to": t, "ok": False, "rows": rows, "levels": ctx.levels, "adjusted_for": "none"}
    per_level = pd.Series(rows["unit"]).groupby(rows["group"]).nunique().reindex(range(G))
    if per_level.isna().any() or (per_level < 2).any():
        out["reason"] = "one_patient_per_group"
        return out
    rg = _subset_rows(rows, rows["group"] >= 0)  # images with a missing condition are left out
    Zg = (rg["group"][:, None] == np.arange(G)[None, :]).astype(float)
    u = _design_tests(rg, m, Zg, _contrasts(G, G), -1.0 if frailty else 0.0, hk, ng)
    # not of full rank, or no variation (the condition means fit the response exactly; the design test checks it, so no
    # adjusted design is fitted then either)
    if not u[0]["ok"]:
        out["reason"] = "no_variation" if u[0]["reason"] == "no_variation" else "design_not_full_rank"
        return out
    if _no_information(rows, G):
        out["reason"] = "no_information"
        return out
    if _too_few_df([x["df"] for x in u], rules):
        out["reason"] = "too_few_df"
        return out
    if rules["min_effective_units"]:
        n_eff = np.asarray(_core.effective_units(rg, rg["unit"], rg["group"], G, u[0]["tau2"]))
        if _few_effective(n_eff, per_level.to_numpy(), rules):
            out["reason"] = "few_effective_units"
            return out
    un = dict(zip(ctx.levels[1:], u, strict=True))
    out.update(ok=True, levels_test=un, unadjusted_levels=un, test={"coef_ref": u[0]["theta"][0], "tau2": u[0]["tau2"]})
    # the follow-up comparison of levels a and b (0-based), run only for pairs the overall test calls (follow_ups())
    out["compare"] = lambda a, b: _level_comparison(
        ctx, rows, f, t, a, b, frailty, variance, adjust, Z_extra, extra_names
    )
    # the overall test: every level equal to the reference, jointly (HTZ)
    out["overall"] = out["unadjusted_overall"] = _joint_test(rg, Zg, _contrasts(G, G), u[0]["tau2"], hk)
    d = _design(ctx, rows, f, adjust, Z_extra, extra_names)
    if d is None:
        return out
    d = _adjusted(d, G, frailty)
    a = _design_tests(d["rows"], m, d["Z"], _contrasts(G, d["q_added"], d), d["tau2"], hk, ng)
    if not a[0]["ok"]:
        out["adjusted_for"] = f"none ({a[0]['reason']})"
        return out
    if _too_few_df([x["df"] for x in a[: G - 1]], rules):
        out["ok"] = False
        out["reason"] = "too_few_df"
        return out
    out["overall"] = _joint_test(d["rows"], d["Z"], _contrasts(G, d["q_added"], d)[: G - 1], a[0]["tau2"], hk)
    out["levels_test"] = dict(zip(ctx.levels[1:], a[: G - 1], strict=True))
    out["effects"] = dict(zip(d["extra"], a[G - 1 :], strict=True))
    out["test"] = {"coef_ref": a[0]["theta"][0], "tau2": a[0]["tau2"]}
    out["adjusted_for"] = d["adjusted_for"]
    out["tau2_image"] = d["omega2"]
    return out


def _level_comparison(ctx, rows, f, t, a, b, frailty, variance, adjust, Z_extra, extra_names) -> dict:
    """The follow-up comparison of levels a and b (0-based) of a pair: level a is the reference.

    The two-condition test (cell_rows_test(), with its rules and adjustments) on the patients of those two levels
    only, as if the data held only them. The between-image variance is estimated again on those patients (from the
    raw rows, when the rows carry the image random effect); the pair's side stays the one chosen from every image, as
    for the overall test.
    """
    n_units = len(ctx.unit_labels)
    first = np.full(n_units, -1)
    first[ctx.image_unit[::-1]] = np.arange(ctx.n_images)[::-1]  # each patient's first image
    lev_unit = np.where(first >= 0, ctx.image_group[np.maximum(first, 0)], -1)  # each patient's level
    sel = np.flatnonzero(np.isin(lev_unit, [a, b]))
    raw = rows.get("raw")
    src = rows if raw is None else raw
    keep = np.isin(src["group"], [a, b])
    s = {k: v[keep] for k, v in src.items() if isinstance(v, np.ndarray)}
    new_unit = np.full(n_units, -1, dtype=np.int32)
    new_unit[sel] = np.arange(len(sel), dtype=np.int32)
    s["unit"] = new_unit[s["unit"]].astype(np.int32)
    s["group"] = (s["group"] == b).astype(np.int32)
    if raw is not None and len(s["O"]):
        h = _core.image_heterogeneity_rows(s, s["unit"])
        h["unit"], h["group"] = s["unit"], s["group"]
        s = h
    if "side" in rows:
        s["side"] = rows["side"]
    sub = replace(ctx, levels=[ctx.levels[a], ctx.levels[b]], unit_labels=[ctx.unit_labels[i] for i in sel])
    return cell_rows_test(sub, s, f, t, frailty, variance, adjust, Z_extra, extra_names)


def cell_pair_test_continuous(ctx, rows, f, t, frailty, variance, adjust, Z_extra, extra_names) -> dict:
    """A continuous condition: the slope of the excess on the condition.

    In the design of the intercept and the centred condition (CR2, Satterthwaite df, tau2 by Paule-Mandel under that
    design), with the same adjustments and rules as for groups (the rules with every patient in one group).
    """
    m = len(ctx.unit_labels)
    hk = variance == "hartung_knapp"
    rules = _rules(rows)
    out = {"from": f, "to": t, "ok": False, "rows": rows, "adjusted_for": "none"}
    rg = _subset_rows(rows, rows["group"] >= 0)  # images with a missing condition are left out
    if not len(rg["img"]):
        out["reason"] = "too_few_units"
        return out
    u = _design_tests(rg, m, _condition_block(ctx, rg), np.array([[0.0, 1.0]]), -1.0 if frailty else 0.0, hk)[0]
    if not u["ok"]:
        out["reason"] = u["reason"]
        return out
    if _no_information(rows, 1):
        out["reason"] = "no_information"
        return out
    if _too_few_df(u["df"], rules):
        out["reason"] = "too_few_df"
        return out
    if rules["min_effective_units"]:
        n_eff = np.asarray(_core.effective_units(rg, rg["unit"], rg["group"], 1, u["tau2"]))
        if _few_effective(n_eff, [len(set(rg["unit"]))], rules):
            out["reason"] = "few_effective_units"
            return out

    def slope(x):
        return {
            "intercept": x["theta"][0],
            "slope": x["estimate"],
            "se": x["se"],
            "df": x["df"],
            "p": x["p"],
            "tau2": x["tau2"],
            "influence": x["influence"],
        }

    out.update(ok=True, test=slope(u), unadjusted=slope(u))
    d = _design(ctx, rows, f, adjust, Z_extra, extra_names)
    if d is None:
        return out
    d = _adjusted(d, 2, frailty)
    a = _design_tests(d["rows"], m, d["Z"], _pad(np.eye(d["q_added"])[1:], d), d["tau2"], hk)
    if not a[0]["ok"]:
        out["adjusted_for"] = f"none ({a[0]['reason']})"
        return out
    if _too_few_df(a[0]["df"], rules):
        out["ok"] = False
        out["reason"] = "too_few_df"
        return out
    out["test"] = slope(a[0])
    out["effects"] = dict(zip(d["extra"], a[1:], strict=True))
    out["adjusted_for"] = d["adjusted_for"]
    out["tau2_image"] = d["omega2"]
    return out


def _effect_names(fits):
    return list(dict.fromkeys(nm for o in fits for nm in o.get("effects", {})))


def _add_effects(row, o, enames):
    for nm in enames:
        e = o.get("effects", {}).get(nm)
        ok = e is not None and e["ok"]
        row[f"{nm}_effect"] = e["estimate"] if ok else np.nan
        row[f"{nm}_p_value"] = e["p"] if ok else np.nan
    return row


FIRST_COLUMNS = [
    "from",
    "to",
    "level",
    "r",
    "side",
    "excess_ref",
    "excess_comp",
    "excess_difference",
    "excess_mean",
    "excess_slope",
    "se",
    "df",
    "p_value",
    "p_adj",
    "overall_F",
    "overall_df1",
    "overall_df2",
    "overall_p_value",
    "overall_p_adj",
    "p_value_best_radius",
    "maxT_converged",
    "tau2",
    "tau2_image",
    "not_tested",
    "adjusted_for",
]


def order_columns(tab):
    """The main test first, then what it was adjusted for and the effects, then the unadjusted test."""
    first = [c for c in FIRST_COLUMNS if c in tab.columns]
    un = [c for c in tab.columns if c.startswith("unadjusted_")]
    return tab[first + [c for c in tab.columns if c not in first and c not in un] + un]


def cell_table(fits, ctx, adjusted) -> pd.DataFrame | None:
    if ctx.continuous:
        return cell_table_continuous(fits, ctx, adjusted)
    if len(ctx.levels) > 2:
        return cell_table_levels(fits, ctx, adjusted)
    ok = [o for o in fits if o["ok"]]
    enames = _effect_names(ok)
    na = dict.fromkeys(("coef_ref", "coef_comp", "difference", "se", "df", "p", "tau2"), np.nan)
    rows = []
    # every requested pair, tested or not (not_tested: why not; None when it was)
    for o in fits:
        x = o["test"] if o["ok"] else na
        row = {
            "from": o["from"],
            "to": o["to"],
            "excess_ref": x["coef_ref"],
            "excess_comp": x["coef_comp"],
            "excess_difference": x["difference"],
            "se": x["se"],
            "df": x["df"],
            "p_value": x["p"],
            "tau2": x["tau2"],
        }
        add_side(row, o)
        if not o["ok"] and "side" in row:
            row["side"] = None
        row["not_tested"] = o.get("not_tested") if o["ok"] else (o.get("reason") or "not_tested")
        if adjusted:
            row["adjusted_for"] = o["adjusted_for"]
            _add_effects(row, o, enames)
            u = o["unadjusted"] if o["ok"] else {"difference": np.nan, "se": np.nan, "df": np.nan, "p": np.nan}
            row.update(
                unadjusted_difference=u["difference"],
                unadjusted_se=u["se"],
                unadjusted_df=u["df"],
                unadjusted_p_value=u["p"],
            )
        rows.append(row)
    if not rows:
        return None
    tab = pd.DataFrame(rows)
    tab["p_adj"] = p_adjust_bh(tab["p_value"])
    if adjusted:
        tab["unadjusted_p_adj"] = p_adjust_bh(tab["unadjusted_p_value"])
    tab.index = tab["from"] + "__" + tab["to"]
    return order_columns(tab)


def cell_table_levels(fits, ctx, adjusted) -> pd.DataFrame | None:
    """More than two conditions: one row per pair and level (contrast with the reference level)."""
    ok = [o for o in fits if o["ok"]]
    enames = _effect_names(ok)
    na = {"theta": [np.nan], "estimate": np.nan, "se": np.nan, "df": np.nan, "p": np.nan, "tau2": np.nan}
    rows = []
    # every requested pair and level, tested or not (not_tested: why not; None when it was)
    for o in fits:
        tests = o["levels_test"].items() if o["ok"] else [(l, na) for l in ctx.levels[1:]]
        for l, d in tests:
            row = {
                "from": o["from"],
                "to": o["to"],
                "level": l,
                "excess_ref": d["theta"][0],
                "excess_difference": d["estimate"],
                "se": d["se"],
                "df": d["df"],
                "p_value": d["p"],
                "tau2": d["tau2"],
            }
            add_side(row, o)
            if not o["ok"] and "side" in row:
                row["side"] = None
            row["not_tested"] = None if o["ok"] else (o.get("reason") or "not_tested")
            ov = _overall(o.get("overall"))
            row.update(overall_F=ov["statistic"], overall_df1=ov["df1"], overall_df2=ov["df2"], overall_p_value=ov["p"])
            if adjusted:
                row["adjusted_for"] = o["adjusted_for"]
                _add_effects(row, o, enames)
                u = o["unadjusted_levels"][l] if o["ok"] else na
                row.update(
                    unadjusted_difference=u["estimate"],
                    unadjusted_se=u["se"],
                    unadjusted_df=u["df"],
                    unadjusted_p_value=u["p"],
                )
                row["unadjusted_overall_p_value"] = _overall(o.get("unadjusted_overall"))["p"]
            rows.append(row)
    if not rows:
        return None
    tab = pd.DataFrame(rows)
    tab["p_adj"] = np.nan
    if adjusted:
        tab["unadjusted_p_adj"] = np.nan
    for l in tab["level"].unique():
        k = (tab["level"] == l).to_numpy()
        tab.loc[k, "p_adj"] = p_adjust_bh(tab.loc[k, "p_value"])
        if adjusted:
            tab.loc[k, "unadjusted_p_adj"] = p_adjust_bh(tab.loc[k, "unadjusted_p_value"])
    # the overall test, once per pair (BH over the pairs)
    key = tab["from"] + "__" + tab["to"]
    first = (tab["level"] == tab["level"].iloc[0]).to_numpy()

    def adj_overall(p):
        return pd.Series(p_adjust_bh(p[first]), index=key[first]).reindex(key).to_numpy()

    tab["overall_p_adj"] = adj_overall(tab["overall_p_value"])
    if adjusted:
        tab["unadjusted_overall_p_adj"] = adj_overall(tab["unadjusted_overall_p_value"])
    tab.index = tab["from"] + "__" + tab["to"] + "__" + tab["level"]
    return order_columns(tab)


FOLLOW_UP_COLUMNS = [
    "from",
    "to",
    "level_ref",
    "level_comp",
    "excess_ref",
    "excess_comp",
    "excess_difference",
    "se",
    "df",
    "p_value",
    "p_threshold",
    "significant",
    "overall_p_value",
    "overall_p_adj",
    "n_comparisons",
    "tau2",
    "not_tested",
]


def cell_follow_ups(fits, tab, ctx, adjusted, alpha) -> pd.DataFrame:
    """The gated follow-up comparisons of more than two conditions.

    For each pair called by BH on the overall test at level ``alpha`` (R of the m pairs with an overall test), all
    G (G - 1) / 2 comparisons of two levels, each the two-condition test of those levels (_level_comparison()),
    tested whenever its two levels pass the rules. Bonferroni within the pair at the Benjamini-Bogomolov level
    alpha R / m: a comparison is significant when p <= alpha R / (m K), K the comparisons tested in its pair. tab:
    the levels table (cell_table_levels()), one block of rows per fit. One row per called pair and comparison (none:
    zero rows).
    """
    from itertools import combinations

    first = np.flatnonzero((tab["level"] == tab["level"].iloc[0]).to_numpy())
    ov_p = tab["overall_p_value"].to_numpy(float)[first]
    ov_adj = tab["overall_p_adj"].to_numpy(float)[first]
    m = int(np.sum(~np.isnan(ov_p)))
    called = np.flatnonzero(~np.isnan(ov_adj) & (ov_adj <= alpha))
    R = len(called)
    cmb = list(combinations(range(len(ctx.levels)), 2))
    rows = []
    for i in called:
        o = fits[i]
        cmp = [o["compare"](a, b) for a, b in cmb]
        tested = [bool(x.get("ok")) and x.get("not_tested") is None and bool(np.isfinite(x["test"]["p"])) for x in cmp]
        K = sum(tested)
        for (a, b), x, ok in zip(cmb, cmp, tested, strict=True):
            z = x["test"] if ok else {}
            row = {
                "from": o["from"],
                "to": o["to"],
                "level_ref": ctx.levels[a],
                "level_comp": ctx.levels[b],
                "excess_ref": z.get("coef_ref", np.nan),
                "excess_comp": z.get("coef_comp", np.nan),
                "excess_difference": z.get("difference", np.nan),
                "se": z.get("se", np.nan),
                "df": z.get("df", np.nan),
                "p_value": z.get("p", np.nan),
                "p_threshold": alpha * R / (m * K) if ok else np.nan,
            }
            row["significant"] = bool(row["p_value"] <= row["p_threshold"]) if ok else np.nan
            row["overall_p_value"] = ov_p[i]
            row["overall_p_adj"] = ov_adj[i]
            row["n_comparisons"] = K
            row["tau2"] = z.get("tau2", np.nan)
            add_side(row, x)
            if ok:
                row["not_tested"] = None
            elif not x.get("ok"):
                row["not_tested"] = x.get("reason") or "not_tested"
            else:
                row["not_tested"] = x.get("not_tested") or "not_tested"
            if adjusted:
                row["adjusted_for"] = x["adjusted_for"]
                u = x["unadjusted"] if ok else {}
                row["unadjusted_difference"] = u.get("difference", np.nan)
                row["unadjusted_p_value"] = u.get("p", np.nan)
            rows.append(row)
    if not rows:  # no pair called: the columns, no rows
        return pd.DataFrame(
            {
                c: pd.Series(
                    dtype=object
                    if c in ("from", "to", "level_ref", "level_comp", "not_tested")
                    else bool
                    if c == "significant"
                    else int
                    if c == "n_comparisons"
                    else float
                )
                for c in FOLLOW_UP_COLUMNS
            }
        )
    fu = pd.DataFrame(rows)
    lead = [c for c in ("from", "to", "level_ref", "level_comp", "side") if c in fu.columns]
    fu = fu[lead + [c for c in fu.columns if c not in lead]]
    fu.index = fu["from"] + "__" + fu["to"] + "__" + fu["level_comp"] + "__" + fu["level_ref"]
    return fu


def _overall(x) -> dict:
    """The overall test of a fit (NaN when it was not tested)."""
    if x is not None and x["ok"]:
        return x
    return dict.fromkeys(("statistic", "df1", "df2", "p"), np.nan)


def cell_table_continuous(fits, ctx, adjusted) -> pd.DataFrame | None:
    """A continuous condition: one row per pair, the excess at the condition's mean and its slope on the condition."""
    ok = [o for o in fits if o["ok"]]
    enames = _effect_names(ok)
    na = dict.fromkeys(("intercept", "slope", "se", "df", "p", "tau2"), np.nan)
    rows = []
    for o in fits:
        x = o["test"] if o["ok"] else na
        row = {
            "from": o["from"],
            "to": o["to"],
            "excess_mean": x["intercept"],
            "excess_slope": x["slope"],
            "se": x["se"],
            "df": x["df"],
            "p_value": x["p"],
            "tau2": x["tau2"],
        }
        add_side(row, o)
        if not o["ok"] and "side" in row:
            row["side"] = None
        row["not_tested"] = None if o["ok"] else (o.get("reason") or "not_tested")
        if adjusted:
            row["adjusted_for"] = o["adjusted_for"]
            _add_effects(row, o, enames)
            u = o["unadjusted"] if o["ok"] else na
            row.update(
                unadjusted_slope=u["slope"], unadjusted_se=u["se"], unadjusted_df=u["df"], unadjusted_p_value=u["p"]
            )
        rows.append(row)
    if not rows:
        return None
    tab = pd.DataFrame(rows)
    tab["p_adj"] = p_adjust_bh(tab["p_value"])
    if adjusted:
        tab["unadjusted_p_adj"] = p_adjust_bh(tab["unadjusted_p_value"])
    tab.index = tab["from"] + "__" + tab["to"]
    return order_columns(tab)


def cell_image_excess(fits, ctx) -> dict:
    out = {}
    for o in fits:
        v = np.full(ctx.n_images, np.nan)
        rows = o.get("rows")
        if rows is not None and len(rows["img"]):
            v[rows["img"]] = (rows["O"] - rows["E"]) / rows["n"]
        out[f"{o['from']}__{o['to']}"] = v
    return out


def cell_condition_information(fits, ctx) -> pd.DataFrame:
    """Two conditions: the information of each condition in every pair's test.

    The sum of its patients' weights in the frailty model (an image's weight in cell_image_weight() is its share of
    it): pairs x conditions, NaN where the pair was not tested.
    """
    rows = []
    for o in fits:
        v = (o.get("unadjusted") or {}).get("group_weight")
        rows.append(np.asarray(v, dtype=float) if v is not None and len(v) == 2 else np.full(2, np.nan))
    return pd.DataFrame(
        np.array(rows).reshape(len(fits), 2),
        index=[f"{o['from']}__{o['to']}" for o in fits],
        columns=list(ctx.levels),
    )


def cell_unit_influence(fits, ctx) -> pd.DataFrame:
    """Each patient's CR2 contribution to every test of the table (its rows, in order).

    Tests x patients (unit order): one row per pair, and with more than two conditions one per pair and level. The test
    is the difference of the conditions, the difference of a level from the reference, the slope of a continuous
    condition, or the score coefficient (the coefficient of M) of a survival outcome; adjusted, when the table's test
    is. The squares of a row sum to the test's squared CR2 standard error; 0 for a patient with no row in the test; NaN
    where the pair was not tested.
    """
    m = len(ctx.unit_labels)
    levels = ctx.levels[1:] if ctx.levels is not None and len(ctx.levels) > 2 else None

    def row(x, ok):
        v = (x or {}).get("influence")
        return np.asarray(v, dtype=float) if ok and v is not None and len(v) == m else np.full(m, np.nan)

    rows, labels = [], []
    for o in fits:
        label = f"{o['from']}__{o['to']}"
        if "surv" in o:
            rows.append(row(o["surv"], bool(o["ok"])))
            labels.append(label)
        elif levels is not None:
            tests = o.get("levels_test") or {}
            rows += [row(tests.get(l), bool(o["ok"])) for l in levels]
            labels += [f"{label}__{l}" for l in levels]
        else:
            x = o.get("test") or {}
            rows.append(row(x, np.isfinite(x.get("p", np.nan))))
            labels.append(label)
    return pd.DataFrame(np.array(rows).reshape(len(labels), m), index=labels, columns=[str(u) for u in ctx.unit_labels])


def cell_image_weight(fits, ctx) -> dict:
    """Per-image weight of every pair.

    The image's share of its condition's information in the frailty model (sums to 1 within each condition);
    NaN where the pair was not tested.
    """
    out = {}
    for o in fits:
        v = np.full(ctx.n_images, np.nan)
        w = (o.get("unadjusted") or {}).get("image_weight")
        if w is not None and len(w):
            v[o["rows"]["img"]] = w
        out[f"{o['from']}__{o['to']}"] = v
    return out
