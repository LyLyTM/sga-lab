import random
import unittest
from fractions import Fraction

from sga_lab.core import (
    actual_rate_bounds, best_sigma_for_degree, code_params, commutes_all,
    css_commutes, css_from_base, cyclic, d_term, design_rate_ceiling,
    dihedral, direct_product, distance_at_least, elementary_abelian,
    example1, example2, exact_distance, five_qubit_code, ga_antipode,
    ga_mul, halving_inflation, lc_css_affine_consistent,
    lc_css_exact_bruteforce, logicals_of_weight,
    min_degree_balanced, min_degree_two_pauli, ml_logical_error_rate,
    overhead_saving, pauli_string, quaternion, qubit_counts,
    random_entry, row_weights, sga_commutation_matrix, sga_lift,
    sigma_bruteforce, sigma_of_counts, steane_code, symmetric3,
)


class TestExamples(unittest.TestCase):
    def test_example1_parameters(self):
        G, HX, HZ, H, n = example1()
        self.assertTrue(commutes_all(H))
        self.assertEqual(code_params(H, n), (12, 4, 8))
        self.assertEqual(sorted(set(row_weights(H))), [5])
        d, witness = exact_distance(H, n, 5)
        self.assertEqual(d, 3)
        self.assertEqual(len(pauli_string(witness, n)), 12)

    def test_example1_counts(self):
        _, _, _, H, n = example1()
        counts = qubit_counts(H, n)
        self.assertEqual(counts.count((1, 1, 2)), 8)   # paper: 8 of 12
        self.assertEqual(counts.count((1, 0, 1)), 4)
        self.assertEqual(sigma_of_counts(counts), 1)
        self.assertEqual(sigma_bruteforce(H, n), 1)

    def test_example2_parameters(self):
        G, HX, HZ, H, n = example2()
        self.assertTrue(commutes_all(H))
        self.assertEqual(code_params(H, n), (18, 6, 12))
        self.assertEqual(sorted(set(row_weights(H))), [6])
        self.assertEqual(max(sum(c) for c in qubit_counts(H, n)), 4)  # w_q
        self.assertEqual(sigma_of_counts(qubit_counts(H, n)), 2)
        self.assertEqual(sigma_bruteforce(H, n), 2)
        d, _ = exact_distance(H, n, 5)
        self.assertEqual(d, 4)

    def test_examples_non_lc_css(self):
        for ex in (example1, example2):
            _, _, _, H, n = ex()
            self.assertFalse(lc_css_affine_consistent(H, n))

    def test_examples_halving_inflation(self):
        for ex in (example1, example2):
            _, _, _, H, n = ex()
            self.assertEqual(halving_inflation(H, n), Fraction(1, 1))


class TestKnownCodes(unittest.TestCase):
    def test_steane(self):
        H, n = steane_code()
        self.assertTrue(commutes_all(H))
        self.assertEqual(code_params(H, n), (7, 1, 6))
        self.assertEqual(exact_distance(H, n, 4)[0], 3)
        self.assertTrue(lc_css_affine_consistent(H, n))
        self.assertEqual(halving_inflation(H, n), Fraction(0, 1))

    def test_five_qubit(self):
        H, n = five_qubit_code()
        self.assertTrue(commutes_all(H))
        self.assertEqual(code_params(H, n), (5, 1, 4))
        self.assertEqual(exact_distance(H, n, 4)[0], 3)
        # The affine relaxation (dropping b_q c_q = 0) is consistent here --
        # the trace-1 exception the paper flags -- but the exact test with
        # b_q c_q = 0 enforced certifies [[5,1,3]] is not LC-CSS.
        self.assertTrue(lc_css_affine_consistent(H, n))
        self.assertFalse(lc_css_exact_bruteforce(H, n))

    def test_five_qubit_saturates_actual_rate_ceiling(self):
        # Proposition A.4: two-axis ceiling k/n <= 1 - 4/(w+1) = 1/5 at w=4,
        # and [[5,1,3]] meets it with equality in (w+1) r >= 4n - b.
        H, n = five_qubit_code()
        w, r, b, slack1, slack2 = actual_rate_bounds(H, n)
        self.assertEqual((w, r), (4, 4))
        self.assertEqual(slack1, 0)
        self.assertGreaterEqual(slack2, 0)

    def test_css_with_y_generators_still_lc_css(self):
        # Row operations mixing X- and Z-checks create Y entries in the
        # check list, but the code is still CSS: the affine test is
        # code-level, the incidence counts are check-list-level.
        H, n = steane_code()
        mixed = list(H)
        a = mixed[0][0] ^ mixed[3][0]
        b = mixed[0][1] ^ mixed[3][1]
        mixed[0] = (a, b)
        self.assertTrue(commutes_all(mixed))
        self.assertTrue(any(all(v > 0 for v in c)
                            for c in qubit_counts(mixed, n)))
        self.assertTrue(lc_css_affine_consistent(mixed, n))


class TestTheorem1(unittest.TestCase):
    def test_min_degrees(self):
        self.assertEqual([min_degree_two_pauli(s) for s in range(1, 7)],
                         [2, 4, 6, 8, 10, 12])
        self.assertEqual([min_degree_balanced(s) for s in range(1, 7)],
                         [2, 3, 5, 6, 8, 9])

    def test_saving_25_percent_even_sigma(self):
        for sigma in (2, 4, 6, 8):
            self.assertEqual(overhead_saving(sigma), Fraction(1, 4))
        self.assertEqual(overhead_saving(3), Fraction(1, 6))
        self.assertEqual(overhead_saving(5), Fraction(1, 5))

    def test_best_sigma_for_degree(self):
        self.assertEqual(best_sigma_for_degree(6, two_pauli=True)[0], 3)
        self.assertEqual(best_sigma_for_degree(6, two_pauli=False)[0], 4)
        self.assertEqual(best_sigma_for_degree(8, two_pauli=True)[0], 4)
        self.assertEqual(best_sigma_for_degree(8, two_pauli=False)[0], 5)
        # equality triples for sigma=4 at degree 6 are permutations of (2,2,2)
        _, triples = best_sigma_for_degree(6, two_pauli=False)
        self.assertIn((2, 2, 2), triples)

    def test_design_rate_ceilings(self):
        # sigma=3: CSS 1-6/w vs non-CSS 1-5/w; sigma=4: 1-8/w vs 1-6/w
        self.assertEqual(design_rate_ceiling(12, 4, True), Fraction(1, 3))
        self.assertEqual(design_rate_ceiling(12, 4, False), Fraction(1, 2))
        self.assertEqual(design_rate_ceiling(10, 3, False), Fraction(1, 2))


class TestGroupAlgebra(unittest.TestCase):
    def test_groups(self):
        self.assertTrue(cyclic(6).is_abelian())
        self.assertFalse(symmetric3().is_abelian())
        self.assertFalse(dihedral(4).is_abelian())
        self.assertFalse(quaternion().is_abelian())
        self.assertEqual(len(elementary_abelian(3).involutions()), 8)
        self.assertEqual(len(quaternion().involutions()), 2)
        self.assertEqual(len(symmetric3().involutions()), 4)

    def test_antipode_is_anti_automorphism(self):
        rng = random.Random(7)
        for G in (cyclic(5), symmetric3(), quaternion()):
            for _ in range(50):
                u = random_entry(rng, G.order, 3)
                v = random_entry(rng, G.order, 3)
                self.assertEqual(
                    ga_antipode(G, ga_mul(G, u, v)),
                    ga_mul(G, ga_antipode(G, v), ga_antipode(G, u)))

    def test_proposition1_criterion(self):
        rng = random.Random(11)
        for G in (cyclic(4), cyclic(5), symmetric3(), dihedral(4)):
            for _ in range(60):
                HX = [[random_entry(rng, G.order, 2) for _ in range(3)]
                      for _ in range(2)]
                HZ = [[random_entry(rng, G.order, 2) for _ in range(3)]
                      for _ in range(2)]
                comm = sga_commutation_matrix(G, HX, HZ)
                criterion = all(v == 0 for row in comm for v in row)
                H, n = sga_lift(G, HX, HZ)
                self.assertEqual(criterion, commutes_all(H))

    def test_d_term_vanishes_on_involutions(self):
        # D = a b^* + b a^* for monomials a=g, b=h vanishes iff (g h^-1)^2=1;
        # in particular g=h an involution gives D=0, and in (Z_2)^r always.
        G = elementary_abelian(3)
        for g in range(G.order):
            for h in range(G.order):
                self.assertEqual(d_term(G, 1 << g, 1 << h), 0)
        G = cyclic(5)
        # g != h in Z_5: (g-h) has order 5, D != 0
        self.assertNotEqual(d_term(G, 1 << 1, 1 << 0), 0)
        self.assertEqual(d_term(G, 1 << 1, 1 << 1), 0)

    def test_css_lift_commutation(self):
        rng = random.Random(3)
        G = cyclic(6)
        for _ in range(60):
            HX = [[random_entry(rng, G.order, 2) for _ in range(3)]]
            HZ = [[random_entry(rng, G.order, 2) for _ in range(3)]]
            H, n = css_from_base(G, HX, HZ)
            self.assertEqual(css_commutes(G, HX, HZ), commutes_all(H))


class TestDistanceAndDecoding(unittest.TestCase):
    def test_logical_counts_example1(self):
        _, _, _, H, n = example1()
        self.assertEqual(len(logicals_of_weight(H, n, 1)), 0)
        self.assertEqual(len(logicals_of_weight(H, n, 2)), 0)
        self.assertGreater(len(logicals_of_weight(H, n, 3)), 0)

    def test_distance_at_least(self):
        _, _, _, H, n = example2()
        self.assertTrue(distance_at_least(H, n, 4))
        self.assertFalse(distance_at_least(H, n, 5))

    def test_ml_decoding_small_p(self):
        H, n = five_qubit_code()
        lo, hi = ml_logical_error_rate(H, n, 0.01)
        self.assertAlmostEqual(lo, hi, places=12)  # exact enumeration
        self.assertGreater(lo, 0)
        self.assertLess(hi, 0.01)  # corrects all weight-1 errors

    def test_ml_decoding_truncated_interval(self):
        _, _, _, H1, n1 = example1()
        lo, hi = ml_logical_error_rate(H1, n1, 0.02, max_weight=3)
        self.assertTrue(0 < lo <= hi < 1)
        self.assertLess(hi - lo, 1e-4)  # tail mass at p=0.02 is tiny


class TestActualRateBounds(unittest.TestCase):
    def test_bounds_hold_on_examples(self):
        for ex in (example1, example2):
            _, _, _, H, n = ex()
            w, r, b, slack1, slack2 = actual_rate_bounds(H, n)
            self.assertGreaterEqual(slack1, 0)
            self.assertGreaterEqual(slack2, 0)
            self.assertGreater(b, 0)


if __name__ == "__main__":
    unittest.main()
