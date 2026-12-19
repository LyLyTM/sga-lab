"""Benchmarks for sga-lab: 15 exact tables.

Run:  python3 benchmarks/bench_sga.py
All enumeration tables are exact; random-search tables use fixed seeds and
report exactly what the search found (absence of a code in a random search
is not a proof of absence).
"""
import random
import sys
import time
from fractions import Fraction
from math import comb

sys.path.insert(0, ".")
from sga_lab.core import *  # noqa: F401,F403
from sga_lab.core import _s3_elements  # noqa: F401

T0 = time.time()


def table(num, title):
    print(f"\n=== Bang {num}: {title} ===")


# ------------------------------------------------------------------ 1
table(1, "Theorem 1: bac qubit toi thieu theo sigma")
print("sigma | two-Pauli wq>= | balanced wq>= | tiet kiem overhead")
for sigma in range(1, 9):
    print(f"{sigma:5d} | {min_degree_two_pauli(sigma):14d} | "
          f"{min_degree_balanced(sigma):13d} | {float(overhead_saving(sigma)):.3f}")
for wq in (4, 6, 8, 9, 12):
    s2, _ = best_sigma_for_degree(wq, two_pauli=True)
    s3, tr = best_sigma_for_degree(wq, two_pauli=False)
    print(f"wq={wq}: sigma max two-Pauli={s2}, balanced={s3} "
          f"(vi du {sorted(set(tuple(sorted(t)) for t in tr))[:3]})")

# ------------------------------------------------------------------ 2
table(2, "Tran design-rate 1-deg/w theo w (sigma=3 va 4)")
print("w | CSS s=3 | nonCSS s=3 | CSS s=4 | nonCSS s=4")
for w in (6, 8, 10, 12, 14, 16, 18):
    vals = [design_rate_ceiling(w, s, tp)
            for s, tp in ((3, True), (3, False), (4, True), (4, False))]
    print(f"{w:2d} | " + " | ".join(f"{float(v):.3f}" for v in vals))

# ------------------------------------------------------------------ 3
table(3, "Kiem chung Table 1 cua bai bao (kd^2/n, dagger, tran Theorem 1)")
# (n, k, d, w, sigma, R_design, kd2/n cong bo, dagger)
paper_table1 = [
    (72, 12, 8, 6, 2, Fraction(0), 10.67, False),
    (300, 60, 11, 6, 2, Fraction(1, 5), 24.20, False),
    (312, 8, 24, 6, 3, Fraction(0), 14.77, False),
    (195, 39, 13, 7, 3, Fraction(1, 5), 33.80, True),
    (84, 22, 10, 8, 4, Fraction(1, 4), 26.19, True),
    (360, 91, 18, 8, 4, Fraction(1, 4), 81.90, True),
    (114, 38, 10, 9, 3, Fraction(1, 3), 33.33, False),
    (330, 68, 21, 9, 4, Fraction(1, 5), 90.87, True),
    (236, 61, 22, 10, 4, Fraction(1, 4), 125.10, True),
    (276, 93, 22, 12, 5, Fraction(1, 3), 163.09, True),
    (301, 130, 19, 14, 4, Fraction(3, 7), 155.91, False),
    (336, 168, 17, 16, 5, Fraction(1, 2), 144.50, True),
    (294, 148, 12, 12, 4, Fraction(1, 2), 72.49, True),
    (294, 169, 10, 14, 4, Fraction(4, 7), 57.48, True),
    (450, 271, 10, 15, 4, Fraction(3, 5), 60.22, True),
    (414, 277, 8, 18, 4, Fraction(2, 3), 42.82, True),
]
bad = 0
for n, k, d, w, sigma, rdes, kd2n, dagger in paper_table1:
    mine = k * d * d / n
    css_ceil = design_rate_ceiling(w, sigma, True)
    non_ceil = design_rate_ceiling(w, sigma, False)
    is_dagger = rdes > css_ceil
    ok = (abs(mine - kd2n) < 0.01 and is_dagger == dagger
          and rdes <= non_ceil)
    bad += 0 if ok else 1
    print(f"[[{n},{k},{d}]] w={w} sigma={sigma} Rdes={float(rdes):.3f} "
          f"kd2/n={mine:.2f} (bai bao {kd2n}) dagger={is_dagger} "
          f"tranCSS={float(css_ceil):.3f} tranNonCSS={float(non_ceil):.3f} "
          f"{'OK' if ok else 'LECH'}")
print(f"tong lech: {bad}/{len(paper_table1)}")

# ------------------------------------------------------------------ 4
table(4, "Tai lap Example 1 ([[12,4,3]] Z_4) va Example 2 ([[18,6,4]] S_3)")
for name, ex, maxw in (("Ex1", example1, 5), ("Ex2", example2, 4)):
    G, HX, HZ, H, n = ex()
    _, k, rank = code_params(H, n)
    counts = qubit_counts(H, n)
    d, witness = exact_distance(H, n, 6)
    spectrum = {w: len(logicals_of_weight(H, n, w))
                for w in range(1, maxw + 1)}
    print(f"{name}: G={G.name} [[{n},{k},{d}]] m={len(H)} rank={rank} "
          f"w={sorted(set(row_weights(H)))} wq_max={max(sum(c) for c in counts)} "
          f"sigma={sigma_of_counts(counts)} counts={sorted(set(counts))}")
    print(f"     chung nhan logical: {pauli_string(witness, n)}; "
          f"so logical theo trong luong {spectrum}")

# ------------------------------------------------------------------ 5
table(5, "Proposition 1: tieu chuan giao hoan HX HZ^* + HZ HX^* = 0")
rng = random.Random(11)
for G in (cyclic(4), cyclic(5), cyclic(6), symmetric3(), dihedral(4),
          elementary_abelian(3), quaternion()):
    for max_terms in (1, 2):
        agree = commuting = trials = 0
        for _ in range(300):
            HX = [[random_entry(rng, G.order, max_terms) for _ in range(3)]
                  for _ in range(2)]
            HZ = [[random_entry(rng, G.order, max_terms) for _ in range(3)]
                  for _ in range(2)]
            comm = sga_commutation_matrix(G, HX, HZ)
            criterion = all(v == 0 for row in comm for v in row)
            H, n = sga_lift(G, HX, HZ)
            agree += criterion == commutes_all(H)
            commuting += criterion
            trials += 1
        print(f"{G.name:8s} max_terms={max_terms}: khop {agree}/{trials}, "
              f"ti le giao hoan {commuting}/{trials}")

# ------------------------------------------------------------------ 6
table(6, "So hang D = a b^* + b a^* cua don thuc: ti le D=0 theo nhom")
for G in (cyclic(4), cyclic(5), cyclic(6), cyclic(7), elementary_abelian(3),
          symmetric3(), dihedral(4), quaternion()):
    zero = sum(1 for g in range(G.order) for h in range(G.order)
               if d_term(G, 1 << g, 1 << h) == 0)
    print(f"{G.name:8s} |G|={G.order} abelian={G.is_abelian()} "
          f"involutions={len(G.involutions())} "
          f"D=0: {zero}/{G.order ** 2} = {zero / G.order ** 2:.3f}")

# ------------------------------------------------------------- searches
SEARCH_CACHE = {}


def sga_search(G, trials=12000, seed=1):
    key = ("sga", G.name, trials, seed)
    if key not in SEARCH_CACHE:
        SEARCH_CACHE[key] = random_sga_search(G, trials=trials, seed=seed)
    return SEARCH_CACHE[key]


def css_search(G, trials=12000, seed=1):
    key = ("css", G.name, trials, seed)
    if key not in SEARCH_CACHE:
        SEARCH_CACHE[key] = random_css_search(G, Jx=1, Jz=1, trials=trials,
                                              seed=seed)
    return SEARCH_CACHE[key]


def summarize(results):
    good = [r for r in results if distance_at_least(r["H"], r["n"], 3)]
    best = max(good, key=lambda r: (r["k"], r["sigma"]), default=None)
    return good, best


# ------------------------------------------------------------------ 7
table(7, "Tim kiem ngau nhien SGA 2x3 (binomial entries, seed co dinh)")
groups7 = [cyclic(4), cyclic(5), cyclic(6), symmetric3(), dihedral(4),
           elementary_abelian(3), quaternion()]
for G in groups7:
    res = sga_search(G)
    good, best = summarize(res)
    b = (f"[[{best['n']},{best['k']},>=3]] w={best['w']} "
         f"sigma={best['sigma']} wq={best['wq']}") if best else "-"
    print(f"{G.name:8s} n={3 * G.order:2d} giu lai {len(res):4d} "
          f"d>=3 {len(good):4d} tot nhat {b}")

# ------------------------------------------------------------------ 8
table(8, "CSS group-algebra cung hinh dang (Jx=Jz=1, L=3) de so sanh")
for G in groups7:
    res = css_search(G)
    good, best = summarize(res)
    b = (f"[[{best['n']},{best['k']},>=3]] w={best['w']} "
         f"sigma={best['sigma']} wq={best['wq']}") if best else "-"
    print(f"{G.name:8s} n={3 * G.order:2d} giu lai {len(res):4d} "
          f"d>=3 {len(good):4d} tot nhat {b}")

# ------------------------------------------------------------------ 9
table(9, "Lift abelian hinh dang co dinh 2x3: Z_m, m tang (Theorem 2)")
for m in range(3, 11):
    G = cyclic(m)
    res = sga_search(G, trials=8000)
    good, best = summarize(res)
    b = (f"k={best['k']} rate={best['k'] / best['n']:.3f} "
         f"sigma={best['sigma']}") if best else "-"
    print(f"Z_{m} n={3 * m:2d} giu lai {len(res):4d} d>=3 {len(good):4d} {b}")

# ----------------------------------------------------------------- 10
table(10, "Lift non-abelian hinh dang co dinh 2x3: D_m va Q_8")
for G in [dihedral(3), dihedral(4), dihedral(5), dihedral(6), quaternion()]:
    res = sga_search(G, trials=8000)
    good, best = summarize(res)
    b = (f"k={best['k']} rate={best['k'] / best['n']:.3f} "
         f"sigma={best['sigma']}") if best else "-"
    print(f"{G.name:4s} n={3 * G.order:2d} giu lai {len(res):4d} "
          f"d>=3 {len(good):4d} {b}")

# ----------------------------------------------------------------- 11
table(11, "Proposition A.2: test LC-CSS affine relaxation vs chinh xac")
Hs, ns = steane_code()
mixed = list(Hs)
mixed[0] = (mixed[0][0] ^ mixed[3][0], mixed[0][1] ^ mixed[3][1])
H5, n5 = five_qubit_code()
_, _, _, H1, n1 = example1()
_, _, _, H2, n2 = example2()
cases = [("Steane [[7,1,3]] CSS", Hs, ns, True),
         ("Steane generator tron Y", mixed, ns, True),
         ("[[5,1,3]]", H5, n5, True),
         ("Ex1 [[12,4,3]]", H1, n1, False),
         ("Ex2 [[18,6,4]]", H2, n2, False)]
for name, H, n, exact_ok in cases:
    relax = lc_css_affine_consistent(H, n)
    exact = lc_css_exact_bruteforce(H, n) if exact_ok else None
    print(f"{name:26s} relaxation nhat quan={relax} "
          f"LC-CSS chinh xac={exact}")

# ----------------------------------------------------------------- 12
table(12, "Proposition A.1: lam phinh trong luong khi symplectic halving")
for name, H, n in (("Steane CSS", Hs, ns), ("[[5,1,3]]", H5, n5),
                   ("Ex1", H1, n1), ("Ex2", H2, n2)):
    infl = halving_inflation(H, n)
    mean_w = Fraction(sum(row_weights(H)), len(H))
    print(f"{name:12s} mean w={float(mean_w):.2f} inflation>={float(infl):.3f} "
          f"mean w_CSS>={float(mean_w + infl):.2f} "
          f"ti le>={float((mean_w + infl) / mean_w):.3f}")
print("can bang (2,2,2)/qubit, wq=6 sigma=4: ti le dung 4/3 = "
      f"{4 / 3:.3f} (Proposition A.1)")

# ----------------------------------------------------------------- 13
table(13, "Proposition A.4: tran actual-rate du thua check")
for name, H, n in (("[[5,1,3]]", H5, n5), ("Steane", Hs, ns),
                   ("Ex1", H1, n1), ("Ex2", H2, n2)):
    w, r, b, slack1, slack2 = actual_rate_bounds(H, n)
    _, k, _ = code_params(H, n)
    print(f"{name:12s} w={w} r={r} b={b} slack1={slack1} slack2={slack2} "
          f"rate={k / n:.3f} tran two-axis 1-4/(w+1)={1 - 4 / (w + 1):.3f}")

# ----------------------------------------------------------------- 14
table(14, "Giai ma ML chinh xac (khu cuc hoa depolarizing, khong mach)")
print("p | [[5,1,3]] | Steane [[7,1,3]] | Ex1 [[12,4,3]] (khoang, cat w<=3) "
      "| Ex1/logical")
for p in (0.005, 0.01, 0.02, 0.05):
    r5 = ml_logical_error_rate(H5, n5, p)[1]
    rs = ml_logical_error_rate(Hs, ns, p)[1]
    lo, hi = ml_logical_error_rate(H1, n1, p, max_weight=3)
    per_logical = 1 - (1 - hi) ** 0.25
    print(f"{p:.3f} | {r5:.3e} | {rs:.3e} | [{lo:.3e}, {hi:.3e}] "
          f"| {per_logical:.3e}")

# ----------------------------------------------------------------- 15
table(15, "Chi phi chung nhan khoang cach: liet ke theo trong luong")
print("n | d | so Pauli w<=d | centralizer 2^(n+k) (k=n/3)")
for n, d in ((12, 3), (18, 4), (24, 4), (30, 6), (72, 8), (124, 12)):
    count = sum(comb(n, w) * 3 ** w for w in range(d + 1))
    print(f"{n:3d} | {d:2d} | {count:14,d} | {2 ** (n + n // 3):.3e}")
t = time.time()
logs = logicals_of_weight(H2, n2, 4)
print(f"Ex2 logical trong luong 4: {len(logs)} operator, "
      f"liet ke {time.time() - t:.2f}s")

print(f"\nTong thoi gian: {time.time() - T0:.1f}s")
