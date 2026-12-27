"""
Diff two inStrain output folders, e.g. the same sample profiled by upstream inStrain and by this branch.

Usage: python compare_profile_outputs.py <a.IS> <b.IS> [--rarefied-exact]

Compares every output/*.tsv and raw_data/*.csv table (order-insensitive, floats with tolerance)
and every covT/clonT/clonTR .hd5 dataset.

Rarefied columns (nucl_diversity_rarefied*, r2_normalized, d_prime_normalized, clonTR values) are
random draws, so by default only their means are printed, marked "check" when they differ by more
than 5%; on a few scaffolds sampling noise alone can exceed that. They never fail the comparison.
Pass --rarefied-exact to compare them exactly, e.g. between two runs of this branch, whose
rarefied diversity is seeded (linkage r2_normalized/d_prime_normalized are still unseeded).

Exits 0 when every deterministic value matches, 1 otherwise.
"""
import glob
import os
import sys

import h5py
import numpy as np
import pandas as pd

RAREFIED_COLS = {'nucl_diversity_rarefied', 'nucl_diversity_rarefied_median', 'r2_normalized', 'd_prime_normalized'}
SKIP_FILES = {'log.log'}
# Columns that legitimately differ between runs (paths, timings)
VOLATILE_COLS = {'location', 'value', 'bam_loc'}
RTOL = 1e-9
RAREFIED_RTOL = 0.05


def read_table(path):
    sep = '\t' if path.endswith('.tsv') else ','
    try:
        return pd.read_csv(path, sep=sep, comment='#' if 'mapping_info' in path else None, low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def canonical(df):
    df = df.copy()
    df = df[[c for c in sorted(df.columns) if not c.startswith('Unnamed')]]
    if len(df) == 0:
        return df
    return df.sort_values(list(df.columns), na_position='last', kind='mergesort').reset_index(drop=True)


def compare_tables(a, b, rarefied_exact):
    """Return (problems, notes); notes summarize the random columns, which never count as problems."""
    problems, notes = [], []
    if set(a.columns) != set(b.columns):
        return [f"columns differ: only_a={set(a.columns) - set(b.columns)} only_b={set(b.columns) - set(a.columns)}"], notes
    if len(a) != len(b):
        return [f"row count {len(a)} != {len(b)}"], notes

    rare = [] if rarefied_exact else [c for c in a.columns if c in RAREFIED_COLS]
    exact_cols = [c for c in a.columns if c not in rare]
    ca, cb = canonical(a[exact_cols]), canonical(b[exact_cols])
    for c in ca.columns:
        x, y = ca[c], cb[c]
        if pd.api.types.is_float_dtype(x) or pd.api.types.is_float_dtype(y):
            xv, yv = x.astype(float).to_numpy(), y.astype(float).to_numpy()
            ok = np.isclose(xv, yv, rtol=RTOL, atol=1e-12, equal_nan=True)
        else:
            # pandas 3 keeps NA through astype(str), and NA != NA
            ok = (x.astype(object).fillna('<NA>').astype(str).to_numpy() ==
                  y.astype(object).fillna('<NA>').astype(str).to_numpy())
        if not ok.all():
            idx = np.where(~ok)[0][:3]
            problems.append(f"col {c}: {int((~ok).sum())} rows differ, e.g. {list(zip(x.iloc[idx], y.iloc[idx]))}")

    # Random columns: report summary stats; flag only large shifts
    for c in rare:
        xa, xb = a[c].astype(float), b[c].astype(float)
        ma, mb = xa.mean(), xb.mean()
        na, nb = int(xa.isna().sum()), int(xb.isna().sum())
        note = f"rarefied col {c}: mean {ma:.6g} vs {mb:.6g}, NaN {na} vs {nb}"
        close = np.isclose(ma, mb, rtol=RAREFIED_RTOL, equal_nan=True)
        notes.append(f"({'random, within 5%' if close else 'random, check: >5% apart'}) {note}")
    return problems, notes


def compare_hd5(pa, pb, rarefied):
    fa, fb = h5py.File(pa, 'r'), h5py.File(pb, 'r')
    ka, kb = set(fa.keys()), set(fb.keys())
    if ka != kb:
        return [f"datasets differ: only_a={sorted(ka - kb)[:5]} only_b={sorted(kb - ka)[:5]}"]
    problems = []
    for k in sorted(ka):
        da, db = np.asarray(fa[k]), np.asarray(fb[k])
        if rarefied:
            # Same covered positions; values are random draws
            if da.shape != db.shape or not np.array_equal(da[1], db[1]):
                problems.append(f"{k}: positions differ")
        elif da.shape != db.shape or not np.allclose(da, db, rtol=RTOL, equal_nan=True):
            problems.append(f"{k}: values differ (shapes {da.shape} {db.shape})")
        if len(problems) > 5:
            break
    return problems


def compare_is(is_a, is_b, rarefied_exact):
    failures = 0
    files = sorted(glob.glob(os.path.join(is_a, 'output', '*.tsv')) +
                   glob.glob(os.path.join(is_a, 'raw_data', '*.csv')) +
                   glob.glob(os.path.join(is_a, 'raw_data', '*.hd5')))
    if not files:
        sys.exit(f"No inStrain output tables found in {is_a}")
    for fa in files:
        rel = os.path.relpath(fa, is_a)
        if os.path.basename(fa) in SKIP_FILES or 'attributes' in fa:
            continue
        # inStrain names output files after the -o folder, so map a's names onto b's
        name_a, name_b = os.path.basename(os.path.normpath(is_a)), os.path.basename(os.path.normpath(is_b))
        fb = os.path.join(is_b, os.path.dirname(rel), os.path.basename(rel).replace(name_a, name_b, 1))
        if not os.path.exists(fb):
            print(f"MISSING {rel}")
            failures += 1
            continue
        if fa.endswith('.hd5'):
            probs, notes = compare_hd5(fa, fb, rarefied=('clonTR' in fa and not rarefied_exact)), []
        else:
            ta, tb = read_table(fa), read_table(fb)
            ta = ta.drop(columns=[c for c in VOLATILE_COLS if c in ta.columns])
            tb = tb.drop(columns=[c for c in VOLATILE_COLS if c in tb.columns])
            probs, notes = compare_tables(ta, tb, rarefied_exact)
        print(f"{'OK  ' if not probs else 'DIFF'} {rel}")
        for p in probs:
            print(f"       {p}")
        for n in notes:
            print(f"       {n}")
        failures += bool(probs)
    return failures


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if len(args) != 2:
        sys.exit(__doc__)
    failures = compare_is(args[0], args[1], '--rarefied-exact' in sys.argv)
    print(f"\n{failures} file(s) differ")
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
