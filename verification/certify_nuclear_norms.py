#!/usr/bin/env python3
"""Certified nuclear-norm comparisons of boundary-scale matrices on BREC.

For every BREC pair (G, H) and every scale s = 1..S this script computes

    B_s = (M M^T)^{s-1} M  over F_2,      C_s = B_s B_s^T  (integer, n x n, PSD),

and decides two questions exactly:

1. Spectra.  The characteristic polynomials of C_s(G) and C_s(H) are computed
   exactly over Z (FLINT).  Different polynomials <=> different spectra.

2. Nuclear norms.  ||B_s||_* = sum_i sqrt(lambda_i(C_s)).  The factor x^k of the
   characteristic polynomial (the k zero eigenvalues) is removed exactly; the
   remaining roots, which are real and positive because C_s is symmetric PSD,
   are isolated with certified ball enclosures (Arb, through python-flint) and
   their square roots are summed with multiplicities in ball arithmetic.  The
   result is an interval that provably contains ||B_s||_*.  Disjoint intervals
   for G and H certify that the nuclear norms differ.  If they overlap, the
   precision is raised (up to MAX_PREC bits); a pair-scale that still overlaps
   is reported as unresolved (possibly equal norms with different spectra).

   Equal characteristic polynomials imply equal nuclear norms, exactly.

For comparison with the implementation used in the paper, the nuclear norm is
also computed in double precision in two ways: from the singular values of B_s
(SVD) and as sum(sqrt(eigvalsh(C_s))).  Their distance to the certified value
measures the floating-point error of each method.

Usage:
    python certify_nuclear_norms.py --brec-dir BREC/customize/Data/raw \
        --max-scale 8 --out-dir results --processes 2

Requirements: numpy, networkx, python-flint (>= 0.6).
"""

import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool

import networkx as nx
import numpy as np
import flint

# --------------------------------------------------------------------- BREC

CATEGORIES = [  # (name, first pair, last pair + 1), 0-based as in the BREC files
    ("Basic", 0, 60),
    ("Simple regular", 60, 110),
    ("Strongly regular", 110, 160),
    ("Extension", 160, 260),
    ("CFI", 260, 360),
    ("4-vertex condition", 360, 380),
    ("Distance regular", 380, 400),
]


def category(pair):
    for name, lo, hi in CATEGORIES:
        if lo <= pair < hi:
            return name
    raise ValueError(pair)


def _b(x):
    return (x.encode() if isinstance(x, str) else bytes(x)).strip()


def load_brec_pairs(raw_dir):
    """The 400 BREC pairs as graph6 byte strings, in the order of BREC's
    customize/dataset_v3.py (pair i = graphs 2i and 2i+1 of brec_v3.npy)."""
    ld = lambda f: np.load(os.path.join(raw_dir, f), allow_pickle=True)
    flat = lambda a: [(_b(a[i]), _b(a[i + 1])) for i in range(0, a.size, 2)]
    rows = lambda a: [(_b(a[i][0]), _b(a[i][1])) for i in range(a.shape[0])]
    pairs = (flat(ld("basic.npy")) + rows(ld("regular.npy")) + flat(ld("str.npy"))
             + rows(ld("extension.npy")) + rows(ld("cfi.npy"))
             + flat(ld("4vtx.npy")) + flat(ld("dr.npy")))
    assert len(pairs) == 400, len(pairs)
    return pairs


# ----------------------------------------------------------- boundary scale

def boundary_scale_matrices(g6, max_scale):
    """[B_1, ..., B_S] as uint8 0/1 arrays (vertex x edge)."""
    G = nx.from_graph6_bytes(g6)
    nodes = list(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    n, edges = len(nodes), list(G.edges())
    M = np.zeros((n, len(edges)), dtype=np.int64)
    for j, (a, b) in enumerate(edges):
        M[idx[a], j] = 1
        M[idx[b], j] = 1
    Qbar = (M @ M.T) & 1                      # (D + A) mod 2
    B, out = M.copy(), []
    for _ in range(max_scale):
        out.append(B.astype(np.uint8))
        B = (Qbar @ B) & 1
    return out


def gram_charpoly(B):
    """Exact characteristic polynomial of B B^T over Z."""
    C = B.astype(np.int64) @ B.astype(np.int64).T
    return flint.fmpz_mat(C.tolist()).charpoly(), C


# ------------------------------------------------------- certified enclosure

START_PREC, MAX_PREC = 128, 4096


def nuclear_norm_interval(charpoly, prec):
    """Rigorous interval (lo, hi), lo <= sum_i sqrt(lambda_i) <= hi, where the
    lambda_i are the roots of `charpoly`, the characteristic polynomial of a
    symmetric PSD integer matrix (so every root is real and >= 0).
    lo and hi are exact binary numbers (arb balls of radius 0)."""
    coeffs = [int(c) for c in charpoly.coeffs()]
    k = next(i for i, c in enumerate(coeffs) if c != 0)   # multiplicity of 0
    q = flint.fmpz_poly(coeffs[k:])                       # positive roots only
    zero = flint.arb(0)
    if q.degree() == 0:
        return zero, zero, 0
    old = flint.ctx.prec
    flint.ctx.prec = prec
    try:
        roots = q.complex_roots()      # certified enclosures, with multiplicity
        assert sum(m for _, m in roots) == q.degree()
        lo_sum, hi_sum = zero, zero
        for c, m in roots:
            re = c.real                # the real root lies in this ball
            lo = re.lower()
            if lo < 0:                 # root >= 0 because the matrix is PSD
                lo = zero
            lo_sum = lo_sum + m * lo.sqrt()
            hi_sum = hi_sum + m * re.upper().sqrt()
        return lo_sum.lower(), hi_sum.upper(), len(roots)
    finally:
        flint.ctx.prec = old


def certified_comparison(pG, pH):
    """Returns (certified_different, (loG, hiG), (loH, hiH), prec, roots)."""
    prec = START_PREC
    while True:
        loG, hiG, rG = nuclear_norm_interval(pG, prec)
        loH, hiH, rH = nuclear_norm_interval(pH, prec)
        if hiG < loH or hiH < loG:     # exact comparisons of binary numbers
            return True, (loG, hiG), (loH, hiH), prec, max(rG, rH)
        if prec >= MAX_PREC:
            return False, (loG, hiG), (loH, hiH), prec, max(rG, rH)
        prec *= 4


def interval_gap(iG, iH):
    """Lower bound on |x - y| for x in iG, y in iH (0 if they overlap),
    rounded down to a double."""
    (loG, hiG), (loH, hiH) = iG, iH
    g = max(loH - hiG, loG - hiH).lower() if (hiG < loH or hiH < loG) else flint.arb(0)
    x = float(g)
    while x > 0 and not (flint.arb(x) <= g):
        x = float(np.nextafter(x, 0.0))
    return x


def fmt_interval(iv):
    lo, hi = iv
    return f"[{lo.str(25, radius=False)}, {hi.str(25, radius=False)}]"


def mid(iv):
    return float((iv[0] + iv[1]) / 2)


# ------------------------------------------------------------------ floating

def float_norms(B, C):
    svd = float(np.linalg.svd(B.astype(float), compute_uv=False).sum()) if B.size else 0.0
    ev = np.linalg.eigvalsh(C.astype(float)) if C.size else np.zeros(0)
    eig = float(np.sqrt(np.clip(ev, 0, None)).sum())
    return svd, eig


# --------------------------------------------------------------------- work

def process_pair(args):
    pair, g6G, g6H, max_scale = args
    t0 = time.time()
    BG = boundary_scale_matrices(g6G, max_scale)
    BH = boundary_scale_matrices(g6H, max_scale)
    rows = []
    for s in range(1, max_scale + 1):
        pG, CG = gram_charpoly(BG[s - 1])
        pH, CH = gram_charpoly(BH[s - 1])
        svdG, eigG = float_norms(BG[s - 1], CG)
        svdH, eigH = float_norms(BH[s - 1], CH)
        row = dict(pair=pair, category=category(pair), scale=s,
                   n=CG.shape[0], m=BG[s - 1].shape[1],
                   spectra_differ=(pG != pH),
                   float_gap_svd=abs(svdG - svdH), float_gap_eigsqrt=abs(eigG - eigH))
        if pG != pH:
            ok, bG, bH, prec, nroots = certified_comparison(pG, pH)
            row.update(norm_certified_different=ok, prec_bits=prec,
                       distinct_roots=nroots,
                       normG=fmt_interval(bG), normH=fmt_interval(bH),
                       certified_gap=interval_gap(bG, bH),
                       float_err_svd=max(abs(svdG - mid(bG)), abs(svdH - mid(bH))),
                       float_err_eigsqrt=max(abs(eigG - mid(bG)), abs(eigH - mid(bH))))
        else:
            row.update(norm_certified_different=False, norms_equal_exactly=True)
        rows.append(row)
    return pair, rows, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--brec-dir", required=True, help="BREC customize/Data/raw")
    ap.add_argument("--max-scale", type=int, default=8)
    ap.add_argument("--out-dir", default="nuclear_norm_results")
    ap.add_argument("--processes", type=int, default=1)
    ap.add_argument("--pairs", type=str, default="",
                    help="comma-separated pair indices (default: all 400)")
    a = ap.parse_args()

    pairs = load_brec_pairs(a.brec_dir)
    todo = [int(x) for x in a.pairs.split(",")] if a.pairs else range(400)
    jobs = [(i, pairs[i][0], pairs[i][1], a.max_scale) for i in todo]
    # largest graphs first, for better load balancing
    jobs.sort(key=lambda j: -len(j[1]))
    os.makedirs(a.out_dir, exist_ok=True)

    results, t0 = {}, time.time()
    with Pool(a.processes) as pool:
        for k, (pair, rows, dt) in enumerate(pool.imap_unordered(process_pair, jobs), 1):
            results[pair] = rows
            if k % 25 == 0 or dt > 30:
                print(f"[{k}/{len(jobs)}] pair {pair} {dt:.1f}s "
                      f"(elapsed {time.time() - t0:.0f}s)", flush=True)

    # ---- per pair-scale CSV
    fields = ["pair", "category", "scale", "n", "m", "spectra_differ",
              "norm_certified_different", "certified_gap", "normG", "normH",
              "prec_bits", "distinct_roots", "float_gap_svd", "float_gap_eigsqrt",
              "float_err_svd", "float_err_eigsqrt"]
    with open(os.path.join(a.out_dir, "pair_scale_certificates.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for p in sorted(results):
            for r in results[p]:
                w.writerow(r)

    # ---- summary
    S = a.max_scale
    def first(p, key, smax):
        return next((r["scale"] for r in results[p] if r["scale"] <= smax and r.get(key)), None)
    summary = {"max_scale": S, "pairs": len(results), "by_scale_limit": {}}
    for smax in sorted({min(6, S), S}):
        spec = {p for p in results if first(p, "spectra_differ", smax)}
        cert = {p for p in results if first(p, "norm_certified_different", smax)}
        by_cat = {}
        for name, lo, hi in CATEGORIES:
            by_cat[name] = dict(spectrum=sum(lo <= p < hi for p in spec),
                                nuclear_norm=sum(lo <= p < hi for p in cert))
        summary["by_scale_limit"][f"s<={smax}"] = dict(
            spectrum_separated=len(spec), nuclear_norm_certified=len(cert),
            spectrum_but_not_norm=sorted(spec - cert), by_category=by_cat,
            pairs_nuclear_norm=sorted(cert))
    diff_rows = [r for p in results for r in results[p] if r["spectra_differ"]]
    unresolved = [(r["pair"], r["scale"]) for r in diff_rows if not r["norm_certified_different"]]
    cert_rows = [r for r in diff_rows if r["norm_certified_different"]]
    summary.update(
        pair_scales_with_different_spectra=len(diff_rows),
        pair_scales_certified=len(cert_rows),
        pair_scales_unresolved=unresolved,
        min_certified_gap=min((r["certified_gap"] for r in cert_rows), default=None),
        max_float_err_svd=max((r["float_err_svd"] for r in cert_rows), default=None),
        max_float_err_eigsqrt=max((r["float_err_eigsqrt"] for r in cert_rows), default=None),
        max_prec_bits=max((r["prec_bits"] for r in cert_rows), default=None),
        seconds=round(time.time() - t0, 1),
        versions=dict(python=sys.version.split()[0], numpy=np.__version__,
                      networkx=nx.__version__, python_flint=flint.__version__),
    )
    # first certified scale and gap per pair (the certificate for f_BS)
    per_pair = []
    for p in sorted(results):
        s = first(p, "norm_certified_different", S)
        if s is not None:
            r = results[p][s - 1]
            per_pair.append(dict(pair=p, category=r["category"], scale=s,
                                 certified_gap=r["certified_gap"],
                                 normG=r["normG"], normH=r["normH"]))
    summary["first_certified_scale_per_pair"] = per_pair
    with open(os.path.join(a.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    for k, v in summary["by_scale_limit"].items():
        print(f"{k}: spectrum separates {v['spectrum_separated']}, nuclear norm "
              f"certified {v['nuclear_norm_certified']}; spectrum but not norm: "
              f"{v['spectrum_but_not_norm']}")
    print(f"pair-scales with different spectra: {len(diff_rows)}, certified: "
          f"{len(cert_rows)}, unresolved: {unresolved}")
    print(f"min certified gap {summary['min_certified_gap']:.3e}; max float error "
          f"SVD {summary['max_float_err_svd']:.1e}, sqrt(eigvalsh) "
          f"{summary['max_float_err_eigsqrt']:.1e}")


if __name__ == "__main__":
    main()
