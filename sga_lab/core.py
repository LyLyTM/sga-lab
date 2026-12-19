"""Exact small-scale simulation of symplectic group-algebra (SGA) quantum
LDPC codes, following Yu et al., arXiv:2612.29199 (submitted 17 Dec 2026).

Everything is exact integer / GF(2) bitmask arithmetic with the standard
library only.  A Pauli operator on n qubits is a pair of bitmasks (a, b):
qubit q carries I/X/Z/Y for (a_q, b_q) = (0,0)/(1,0)/(0,1)/(1,1).
A check matrix H is a list of such rows.  Distance is certified exactly by
enumerating Pauli operators by increasing weight and testing syndrome zero
plus non-membership in the stabilizer row space -- the same logical task the
paper's PauliVise certifier performs at large n, done here by brute force.
"""
from __future__ import annotations

import itertools
import random
from fractions import Fraction


# ---------------------------------------------------------------- GF(2) --
def parity(x: int) -> int:
    return bin(x).count("1") & 1


def gf2_rank(rows, ncols=None):
    rows = list(rows)
    rank = 0
    piv = {}
    for r in rows:
        x = r
        while x:
            p = x.bit_length() - 1
            if p in piv:
                x ^= piv[p]
            else:
                piv[p] = x
                rank += 1
                break
    return rank


def gf2_basis(rows):
    """Row-echelon basis as dict pivot -> row (highest set bit is pivot)."""
    piv = {}
    for r in rows:
        x = r
        while x:
            p = x.bit_length() - 1
            if p in piv:
                x ^= piv[p]
            else:
                piv[p] = x
                break
    return piv


def gf2_reduce(x, piv):
    while x:
        p = x.bit_length() - 1
        if p in piv:
            x ^= piv[p]
        else:
            return x
    return 0


def gf2_nullspace(rows, ncols):
    """Basis (as ints over ncols bits) of {x : M x = 0} for rows of M."""
    # RREF
    mat = [r for r in rows if r]
    pivots = []
    r = 0
    for c in range(ncols - 1, -1, -1):
        sel = None
        for i in range(r, len(mat)):
            if (mat[i] >> c) & 1:
                sel = i
                break
        if sel is None:
            continue
        mat[r], mat[sel] = mat[sel], mat[r]
        for i in range(len(mat)):
            if i != r and ((mat[i] >> c) & 1):
                mat[i] ^= mat[r]
        pivots.append(c)
        r += 1
        if r == len(mat):
            break
    free = [c for c in range(ncols) if c not in pivots]
    basis = []
    for f in free:
        x = 1 << f
        for i, c in enumerate(pivots):
            if (mat[i] >> f) & 1:
                x |= 1 << c
        basis.append(x)
    return basis


def gf2_solve_affine(equations, nvars):
    """equations: list of (mask, rhs).  Return one solution int or None."""
    piv = {}
    for mask, rhs in equations:
        x, y = mask, rhs
        while x:
            p = x.bit_length() - 1
            if p in piv:
                pm, pr = piv[p]
                x ^= pm
                y ^= pr
            else:
                piv[p] = (x, y)
                break
        else:
            if y:
                return None
    sol = 0
    for p in sorted(piv):
        mask, rhs = piv[p]
        # mask has pivot p and only lower bits besides p (echelon), but lower
        # bits may include other pivots; resolve in increasing order.
        val = rhs ^ parity(mask & sol & ~(1 << p))
        if val:
            sol |= 1 << p
    # verify (cheap, nvars small)
    for mask, rhs in equations:
        if parity(mask & sol) != rhs:
            # fall back: brute force if small
            if nvars <= 24:
                for cand in range(1 << nvars):
                    if all(parity(m & cand) == r for m, r in equations):
                        return cand
                return None
            return None
    return sol


# ------------------------------------------------------------- Pauli rows --
# A check matrix H is a list of (a, b) mask pairs on n qubits.

def pauli_weight(a, b):
    return bin(a | b).count("1")


def symplectic_inner(u, v):
    (a, b), (a2, b2) = u, v
    return parity(a & b2) ^ parity(b & a2)


def commutes_all(H):
    return all(symplectic_inner(H[i], H[j]) == 0
               for i in range(len(H)) for j in range(i + 1, len(H)))


def row_weights(H):
    return [pauli_weight(a, b) for a, b in H]


def qubit_counts(H, n):
    """Per qubit (w_X, w_Y, w_Z) incidence counts across checks."""
    counts = []
    for q in range(n):
        x = y = z = 0
        for a, b in H:
            aq, bq = (a >> q) & 1, (b >> q) & 1
            if aq and bq:
                y += 1
            elif aq:
                x += 1
            elif bq:
                z += 1
        counts.append((x, y, z))
    return counts


def sigma_of_counts(counts):
    """Minimum single-qubit syndrome weight from incidence counts:
    |s(P_q)| = w_q - w_{q,P}, so sigma = min_q (w_q - max_P w_{q,P})."""
    return min(sum(c) - max(c) for c in counts)


def syndrome(H, err):
    a, b = err
    s = 0
    for i, (ha, hb) in enumerate(H):
        if parity(ha & b) ^ parity(hb & a):
            s |= 1 << i
    return s


def sigma_bruteforce(H, n):
    best = None
    for q in range(n):
        for err in ((1 << q, 0), (0, 1 << q), (1 << q, 1 << q)):
            w = bin(syndrome(H, err)).count("1")
            best = w if best is None else min(best, w)
    return best


def code_params(H, n):
    """(n, k, rank) with k = n - rank(H) for a commuting check matrix."""
    rows = [a | (b << n) for a, b in H]
    rank = gf2_rank(rows)
    return n, n - rank, rank


def stabilizer_basis(H, n):
    return gf2_basis([a | (b << n) for a, b in H])


def in_stabilizer(err, n, piv):
    a, b = err
    return gf2_reduce(a | (b << n), piv) == 0


def iter_pauli_weight(n, w):
    """All (a, b) Pauli operators of exact weight w."""
    for support in itertools.combinations(range(n), w):
        for letters in itertools.product((1, 2, 3), repeat=w):
            a = b = 0
            for q, letter in zip(support, letters):
                if letter & 1:
                    a |= 1 << q
                if letter & 2:
                    b |= 1 << q
            yield a, b


def logicals_of_weight(H, n, w, piv=None):
    """All weight-w Pauli operators in the centralizer but not stabilizer."""
    if piv is None:
        piv = stabilizer_basis(H, n)
    out = []
    for err in iter_pauli_weight(n, w):
        if syndrome(H, err) == 0 and not in_stabilizer(err, n, piv):
            out.append(err)
    return out


def exact_distance(H, n, max_w=6):
    """Exact distance by weight enumeration; returns (d, witness) with
    d = None if no logical operator of weight <= max_w exists."""
    piv = stabilizer_basis(H, n)
    for w in range(1, max_w + 1):
        logs = logicals_of_weight(H, n, w, piv)
        if logs:
            return w, logs[0]
    return None, None


def pauli_string(err, n):
    a, b = err
    chars = []
    for q in range(n):
        aq, bq = (a >> q) & 1, (b >> q) & 1
        chars.append("IYZX"[aq + 2 * bq] if (aq or bq) else "I")
    # map: (1,0)=X (0,1)=Z (1,1)=Y
    out = []
    for q in range(n):
        aq, bq = (a >> q) & 1, (b >> q) & 1
        out.append({(0, 0): "I", (1, 0): "X", (0, 1): "Z", (1, 1): "Y"}[(aq, bq)])
    return "".join(out)


# ----------------------------------------------------------------- groups --
class Group:
    """Finite group given by a multiplication table on range(order)."""

    def __init__(self, name, table):
        self.name = name
        self.table = table
        self.order = len(table)
        self.identity = next(
            e for e in range(self.order)
            if all(table[e][g] == g and table[g][e] == g
                   for g in range(self.order)))
        self.inv = [next(h for h in range(self.order)
                          if table[g][h] == self.identity)
                    for g in range(self.order)]

    def mul(self, g, h):
        return self.table[g][h]

    def is_abelian(self):
        return all(self.table[g][h] == self.table[h][g]
                   for g in range(self.order) for h in range(self.order))

    def involutions(self):
        return [g for g in range(self.order)
                if self.table[g][g] == self.identity]


def cyclic(m):
    return Group(f"Z_{m}", [[(g + h) % m for h in range(m)] for g in range(m)])


def elementary_abelian(r):
    n = 1 << r
    return Group(f"(Z_2)^{r}", [[g ^ h for h in range(n)] for g in range(n)])


def direct_product(G, H):
    n, m = G.order, H.order
    table = [[0] * (n * m) for _ in range(n * m)]
    for g1 in range(n):
        for h1 in range(m):
            for g2 in range(n):
                for h2 in range(m):
                    table[g1 * m + h1][g2 * m + h2] = \
                        G.table[g1][g2] * m + H.table[h1][h2]
    return Group(f"{G.name}x{H.name}", table)


def symmetric3():
    perms = list(itertools.permutations(range(3)))
    index = {p: i for i, p in enumerate(perms)}
    table = [[0] * 6 for _ in range(6)]
    for i, p in enumerate(perms):
        for j, q in enumerate(perms):
            table[i][j] = index[tuple(p[q[k]] for k in range(3))]
    return Group("S_3", table)


def dihedral(m):
    """Dihedral group of order 2m: elements r^i and r^i s."""
    n = 2 * m
    table = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            # element = (power, flip); (i,f)(j,g) = (i + (-1)^f j, f+g)
            pi, fi = i % m, i // m
            pj, fj = j % m, j // m
            p = (pi + (pj if fi == 0 else -pj)) % m
            table[i][j] = p + m * ((fi + fj) % 2)
    return Group(f"D_{m}", table)


def quaternion():
    # elements 1,-1,i,-i,j,-j,k,-k encoded 0..7
    base = {0: (0, 1), 1: (1, 1), 2: (2, 1), 3: (3, 1)}  # unit -> (axis, sign)
    # axis 0=1,1=i,2=j,3=k ; sign encoded in low bit of index
    def decode(x):
        return x // 2, 1 if x % 2 == 0 else -1
    def encode(axis, sign):
        return axis * 2 + (0 if sign > 0 else 1)
    mult = {  # (axis1, axis2) -> (axis, sign)
        (0, 0): (0, 1), (0, 1): (1, 1), (0, 2): (2, 1), (0, 3): (3, 1),
        (1, 0): (1, 1), (1, 1): (0, -1), (1, 2): (3, 1), (1, 3): (2, -1),
        (2, 0): (2, 1), (2, 1): (3, -1), (2, 2): (0, -1), (2, 3): (1, 1),
        (3, 0): (3, 1), (3, 1): (2, 1), (3, 2): (1, -1), (3, 3): (0, -1),
    }
    table = [[0] * 8 for _ in range(8)]
    for x in range(8):
        for y in range(8):
            ax, sx = decode(x)
            ay, sy = decode(y)
            axis, sign = mult[(ax, ay)]
            table[x][y] = encode(axis, sign * sx * sy)
    return Group("Q_8", table)


# --------------------------------------------------------- group algebra --
# An element of F2[G] is a bitmask over group elements.

def ga_mul(G, u, v):
    out = 0
    gu = [g for g in range(G.order) if (u >> g) & 1]
    gv = [g for g in range(G.order) if (v >> g) & 1]
    for g in gu:
        for h in gv:
            out ^= 1 << G.table[g][h]
    return out


def ga_antipode(G, u):
    out = 0
    for g in range(G.order):
        if (u >> g) & 1:
            out ^= 1 << G.inv[g]
    return out


def ga_mat_mul(G, A, B):
    """A (JxL) times B (LxM) over F2[G]; B entries already antipoded if the
    caller wants A B^*."""
    J, L, M = len(A), len(B), len(B[0])
    out = [[0] * M for _ in range(J)]
    for i in range(J):
        for ell in range(L):
            if A[i][ell]:
                for j in range(M):
                    if B[ell][j]:
                        out[i][j] ^= ga_mul(G, A[i][ell], B[ell][j])
    return out


def sga_commutation_matrix(G, HX, HZ):
    """HX HZ^* + HZ HX^* over F2[G] (Proposition 1).  Zero iff lift commutes."""
    J = len(HX)
    L = len(HX[0])
    HZs = [[ga_antipode(G, HZ[j][ell]) for j in range(J)] for ell in range(L)]
    HXs = [[ga_antipode(G, HX[j][ell]) for j in range(J)] for ell in range(L)]
    A = ga_mat_mul(G, HX, HZs)
    B = ga_mat_mul(G, HZ, HXs)
    return [[A[i][j] ^ B[i][j] for j in range(J)] for i in range(J)]


def sga_lift(G, HX, HZ):
    """Lift base matrices to a check matrix H on n = L|G| qubits.

    Right-regular representation [B(g)]_{h,k} = delta_{k, h g}: check row
    (i, h) has support {(ell, h g) : g in supp(entry)} in each block ell.
    Returns (H, n)."""
    J, L = len(HX), len(HX[0])
    H = []
    for i in range(J):
        for h in range(G.order):
            a = b = 0
            for ell in range(L):
                for g in range(G.order):
                    if (HX[i][ell] >> g) & 1:
                        a |= 1 << (ell * G.order + G.table[h][g])
                    if (HZ[i][ell] >> g) & 1:
                        b |= 1 << (ell * G.order + G.table[h][g])
            H.append((a, b))
    return H, L * G.order


def base_row_weights(HX, HZ):
    return [sum(bin(HX[i][ell] | HZ[i][ell]).count("1")
                for ell in range(len(HX[0]))) for i in range(len(HX))]


def d_term(G, a, b):
    """D = a b^* + b a^* for one base entry (Proposition 1, Eq. 7)."""
    return ga_mul(G, a, ga_antipode(G, b)) ^ ga_mul(G, b, ga_antipode(G, a))


# ------------------------------------------------------- paper examples --
def example1():
    """[[12,4,3]] over Z_4, Eq. (9).  g = 1 (generator), element g^t = t."""
    G = cyclic(4)
    def m(*ts):
        out = 0
        for t in ts:
            out |= 1 << (t % 4)
        return out
    HX = [[m(0, 1), 0, m(0)],
          [0, m(1), m(1)]]
    HZ = [[m(1), m(1), m(0, 1)],
          [m(0, 1), 0, m(3)]]
    H, n = sga_lift(G, HX, HZ)
    return G, HX, HZ, H, n


def _s3_elements():
    """Map names to S_3 element indices with r=(0 1 2), s=(1 0) transposition
    acting as permutations; s r = r^2 s must hold under composition."""
    perms = list(itertools.permutations(range(3)))
    index = {p: i for i, p in enumerate(perms)}
    r = (1, 2, 0)   # 0->1,1->2,2->0
    s = (1, 0, 2)   # swap 0,1
    def comp(p, q):
        return tuple(p[q[k]] for k in range(3))
    elems = {
        "1": index[(0, 1, 2)],
        "r": index[r],
        "r2": index[comp(r, r)],
        "s": index[s],
        "rs": index[comp(r, s)],
        "r2s": index[comp(comp(r, r), s)],
    }
    return elems


def example2():
    """[[18,6,4]] over S_3, Eq. (10)."""
    G = symmetric3()
    e = _s3_elements()
    def m(*names):
        out = 0
        for name in names:
            out |= 1 << e[name]
        return out
    HX = [[m("r", "s"), m("1"), m("r")],
          [m("1"), m("s"), m("rs")]]
    HZ = [[m("s"), m("s"), m("s")],
          [m("r"), m("r", "s"), m("s")]]
    H, n = sga_lift(G, HX, HZ)
    return G, HX, HZ, H, n


# ------------------------------------------------------------- CSS codes --
def steane_code():
    """[[7,1,3]] CSS: Hamming [7,4] parity checks for both X and Z."""
    cols = [0b011, 0b101, 0b110, 0b111, 0b001, 0b010, 0b100]
    # rows of parity-check matrix: bit i of each column
    rows = []
    for i in range(3):
        mask = 0
        for q, c in enumerate(cols):
            if (c >> i) & 1:
                mask |= 1 << q
        rows.append(mask)
    H = [(r, 0) for r in rows] + [(0, r) for r in rows]
    return H, 7


def five_qubit_code():
    """[[5,1,3]] cyclic code: XZZXI and cyclic shifts."""
    gens = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
    H = []
    for s in gens:
        a = b = 0
        for q, ch in enumerate(s):
            if ch in "XY":
                a |= 1 << q
            if ch in "ZY":
                b |= 1 << q
        H.append((a, b))
    return H, 5


def css_from_base(G, HX, HZ):
    """CSS group-algebra code: HX rows become X-checks, HZ rows Z-checks.
    Commutes iff HX HZ^* = 0."""
    Jx, L = len(HX), len(HX[0])
    Jz = len(HZ)
    H = []
    for i in range(Jx):
        for h in range(G.order):
            a = 0
            for ell in range(L):
                for g in range(G.order):
                    if (HX[i][ell] >> g) & 1:
                        a |= 1 << (ell * G.order + G.table[h][g])
            H.append((a, 0))
    for i in range(Jz):
        for h in range(G.order):
            b = 0
            for ell in range(L):
                for g in range(G.order):
                    if (HZ[i][ell] >> g) & 1:
                        b |= 1 << (ell * G.order + G.table[h][g])
            H.append((0, b))
    return H, L * G.order


def css_commutes(G, HX, HZ):
    Jz, L = len(HZ), len(HX[0])
    HZs = [[ga_antipode(G, HZ[j][ell]) for j in range(Jz)] for ell in range(L)]
    prod = ga_mat_mul(G, HX, HZs)
    return all(v == 0 for row in prod for v in row)


# -------------------------------------------------- Theorem 1 arithmetic --
def min_degree_two_pauli(sigma):
    return 2 * sigma


def min_degree_balanced(sigma):
    return (3 * sigma + 1) // 2  # ceil(3 sigma / 2)


def design_rate_ceiling(w, sigma, two_pauli):
    deg = min_degree_two_pauli(sigma) if two_pauli else min_degree_balanced(sigma)
    return Fraction(1, 1) - Fraction(deg, w)


def overhead_saving(sigma):
    """Fraction of check overhead saved by balanced vs two-Pauli."""
    two = min_degree_two_pauli(sigma)
    bal = min_degree_balanced(sigma)
    return Fraction(two - bal, two)


def best_sigma_for_degree(wq, two_pauli):
    """Max sigma over incidence triples of total degree <= wq."""
    best = 0
    best_triples = []
    for x in range(wq + 1):
        for y in range(wq + 1 - x):
            for z in range(wq + 1 - x - y):
                if two_pauli and sum(1 for v in (x, y, z) if v) > 2:
                    continue
                s = (x + y + z) - max(x, y, z)
                if s > best:
                    best, best_triples = s, [(x, y, z)]
                elif s == best:
                    best_triples.append((x, y, z))
    return best, best_triples


# ------------------------------------------- Proposition A.1 / A.2 / A.4 --
def halving_inflation(H, n):
    """Lower bound on mean parent CSS row weight minus mean row weight:
    (1/m) sum_q min_P w_{q,P}  (Proposition A.1, Eq. 12)."""
    counts = qubit_counts(H, n)
    return Fraction(sum(min(c) for c in counts), len(H))


def lc_css_affine_consistent(H, n):
    """Proposition A.2 affine relaxation: variables (a_q, b_q, c_q) per
    qubit, P_q = [[a_q, b_q], [c_q, 1 + a_q]]; equations h^T P g = 0 for
    all stabilizer rows g and all h in the binary annihilator of rowspan(H).
    Inconsistent => certified non-LC-CSS.  Returns True if consistent."""
    rows = [a | (b << n) for a, b in H]
    annihilator = gf2_nullspace(rows, 2 * n)
    equations = []
    for g_a, g_b in H:
        for h in annihilator:
            h_a, h_b = h & ((1 << n) - 1), h >> n
            # h^T P g = sum_q [h_a (a_q g_a + b_q g_b)
            #                  + h_b (c_q g_a + (1+a_q) g_b)]  (bits per qubit)
            mask = 0
            const = 0
            for q in range(n):
                ha, hb = (h_a >> q) & 1, (h_b >> q) & 1
                ga, gb = (g_a >> q) & 1, (g_b >> q) & 1
                if ha and ga:
                    mask ^= 1 << (3 * q)
                if ha and gb:
                    mask ^= 1 << (3 * q + 1)
                if hb and ga:
                    mask ^= 1 << (3 * q + 2)
                if hb and gb:
                    mask ^= 1 << (3 * q)
                    const ^= 1
            equations.append((mask, const))
    return gf2_solve_affine(equations, 3 * n) is not None


def lc_css_exact_bruteforce(H, n):
    """Exact Proposition A.2 test with b_q c_q = 0 enforced, by enumerating
    the 6 admissible (a_q, b_q, c_q) per qubit.  Only for small n.
    Returns True iff the code is LC-CSS."""
    rows = [a | (b << n) for a, b in H]
    annihilator = gf2_nullspace(rows, 2 * n)
    options = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)
               if b & c == 0]
    for choice in itertools.product(options, repeat=n):
        ok = True
        for g_a, g_b in H:
            for h in annihilator:
                h_a, h_b = h & ((1 << n) - 1), h >> n
                acc = 0
                for q in range(n):
                    a_q, b_q, c_q = choice[q]
                    ha, hb = (h_a >> q) & 1, (h_b >> q) & 1
                    ga, gb = (g_a >> q) & 1, (g_b >> q) & 1
                    acc ^= (ha & ((a_q & ga) ^ (b_q & gb))) ^ \
                           (hb & ((c_q & ga) ^ ((1 ^ a_q) & gb)))
                if acc:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            return True
    return False


def actual_rate_bounds(H, n):
    """Proposition A.4 quantities: (w, r, b, lhs1-rhs1, lhs2-rhs2)."""
    w = max(row_weights(H))
    _, k, rank = code_params(H, n)
    counts = qubit_counts(H, n)
    b = sum(1 for c in counts if all(v > 0 for v in c))
    return w, rank, b, (w + 1) * rank - (4 * n - b), (2 * w + 1) * rank - 6 * n


# ------------------------------------------------------------ random SGA --
def random_entry(rng, order, max_terms=2, p_zero=0.15):
    if rng.random() < p_zero:
        return 0
    terms = rng.randint(1, max_terms)
    out = 0
    for g in rng.sample(range(order), min(terms, order)):
        out ^= 1 << g
    return out


def random_sga_search(G, J=2, L=3, trials=4000, seed=0, max_terms=2,
                      w_range=(4, 8), min_sigma=2):
    """Sample base matrices, keep commuting lifts, score exact parameters.
    Returns list of dicts sorted by (d>=3, k, sigma) descending."""
    rng = random.Random(seed)
    results = []
    seen = set()
    for _ in range(trials):
        HX = [[random_entry(rng, G.order, max_terms) for _ in range(L)]
              for _ in range(J)]
        HZ = [[random_entry(rng, G.order, max_terms) for _ in range(L)]
              for _ in range(J)]
        key = (tuple(tuple(r) for r in HX), tuple(tuple(r) for r in HZ))
        if key in seen:
            continue
        seen.add(key)
        comm = sga_commutation_matrix(G, HX, HZ)
        if any(v for row in comm for v in row):
            continue
        weights = base_row_weights(HX, HZ)
        if not all(w_range[0] <= w <= w_range[1] for w in weights):
            continue
        H, n = sga_lift(G, HX, HZ)
        counts = qubit_counts(H, n)
        sigma = sigma_of_counts(counts)
        if sigma < min_sigma:
            continue
        _, k, rank = code_params(H, n)
        if k <= 0:
            continue
        results.append({"HX": HX, "HZ": HZ, "H": H, "n": n, "k": k,
                        "sigma": sigma, "w": max(weights),
                        "wq": max(sum(c) for c in counts),
                        "counts": counts})
    return results


def random_css_search(G, Jx=1, Jz=1, L=3, trials=4000, seed=0, max_terms=2,
                      w_range=(4, 8), min_sigma=2):
    rng = random.Random(seed)
    results = []
    seen = set()
    for _ in range(trials):
        HX = [[random_entry(rng, G.order, max_terms) for _ in range(L)]
              for _ in range(Jx)]
        HZ = [[random_entry(rng, G.order, max_terms) for _ in range(L)]
              for _ in range(Jz)]
        key = (tuple(tuple(r) for r in HX), tuple(tuple(r) for r in HZ))
        if key in seen:
            continue
        seen.add(key)
        if not css_commutes(G, HX, HZ):
            continue
        weights = [sum(bin(e).count("1") for e in row) for row in HX + HZ]
        if not all(w_range[0] <= w <= w_range[1] for w in weights):
            continue
        H, n = css_from_base(G, HX, HZ)
        counts = qubit_counts(H, n)
        sigma = sigma_of_counts(counts)
        if sigma < min_sigma:
            continue
        _, k, rank = code_params(H, n)
        if k <= 0:
            continue
        results.append({"HX": HX, "HZ": HZ, "H": H, "n": n, "k": k,
                        "sigma": sigma, "w": max(weights),
                        "wq": max(sum(c) for c in counts),
                        "counts": counts})
    return results


def distance_at_least(H, n, d):
    """True iff no logical operator of weight < d (exact enumeration)."""
    piv = stabilizer_basis(H, n)
    for w in range(1, d):
        if logicals_of_weight(H, n, w, piv):
            return False
    return True


# --------------------------------------------------------------- decoding --
def ml_logical_error_rate(H, n, p, max_weight=None):
    """Logical error rate under depolarizing noise (each qubit: I w.p. 1-p,
    X/Y/Z w.p. p/3 each) with maximum-likelihood coset decoding.

    Errors are enumerated by increasing weight up to max_weight (default n,
    i.e. exact).  Returns (lower, upper) bounds on the logical error rate:
    the unenumerated tail mass widens the interval, so with max_weight=n
    lower == upper exactly."""
    from collections import defaultdict
    from math import comb
    if max_weight is None:
        max_weight = n
    piv = stabilizer_basis(H, n)
    by_syndrome = defaultdict(lambda: defaultdict(float))
    enumerated = 0.0
    for w in range(max_weight + 1):
        prob = (p / 3) ** w * (1 - p) ** (n - w)
        for err in iter_pauli_weight(n, w):
            enumerated += prob
            # logical class representative: reduce (a|b) by stabilizer basis;
            # two errors with the same syndrome differ by a centralizer
            # element, and share the reduced form iff same logical class.
            rep = gf2_reduce(err[0] | (err[1] << n), piv)
            by_syndrome[syndrome(H, err)][rep] += prob
    tail = sum(comb(n, w) * p ** w * (1 - p) ** (n - w)
               for w in range(max_weight + 1, n + 1))
    success = sum(max(classes.values()) for classes in by_syndrome.values())
    # ML success from enumerated errors is a lower bound on true success
    # only up to tail mass shifting class winners; bound both sides by tail.
    lower = max(0.0, 1.0 - success - tail)
    upper = min(1.0, 1.0 - success)
    return lower, upper
