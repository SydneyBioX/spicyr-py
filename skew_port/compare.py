import sys, numpy as np, pandas as pd
sys.path.insert(0, "/dskh/nobackup/ellisp/team-patrick/scratch/worktrees/spicyr-py/tests")
import test_shared_cases as t
mx_all = mx_p = 0.0; where = None; n = 0
for nm, args in t.CASES.items():
    res = t.run(args)
    for tab, f in ((res.cell_results, f"{nm}.csv"),):
        exp = pd.read_csv(t.HERE / f, index_col=0)
        got = tab.loc[exp.index]
        for c in exp.columns:
            if exp[c].dtype.kind not in "fi" or c not in got: continue
            a, b = got[c].to_numpy(float), exp[c].to_numpy(float)
            ok = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > 1e-12)
            if not ok.any(): continue
            r = np.max(np.abs(a[ok] - b[ok]) / np.abs(b[ok]))
            if r > mx_all: mx_all, where = r, (nm, c)
            if c in ("p_value", "unadjusted_p_value"):
                mx_p = max(mx_p, r); n += ok.sum()
print("cases", len(t.CASES), "p-values compared", n)
print("max rel diff p_value", mx_p)
print("max rel diff any numeric column", mx_all, where)
