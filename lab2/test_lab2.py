import unittest
from dataclasses import replace
import numpy as np

from config import DEFAULT_PROBLEM, GA_REPAIR_INV, GA_PENALTY_INV
from data_gen import generate_dataset, build_problem_matrices
from representation import (
    create_random_chromosome,
    decode_chromosome,
    repair_routes,
    encode_routes,
    evaluate_routes,
)
from operators import order_crossover, swap_mutation, inversion_mutation
from algorithms import run_ga, run_random_feasible_search, run_greedy_nearest_neighbor


class TestLab2CVRP(unittest.TestCase):
    def setUp(self):
        self.problem = DEFAULT_PROBLEM
        self.rng = np.random.default_rng(42)
        self.dataset = generate_dataset(self.problem, "results/dataset_v13.json")
        self.dist_matrix, self.coords, self.demands = build_problem_matrices(self.dataset)
        self.expected_genes = set(range(1, self.problem.n_points + 1)) | set(
            range(-1, -self.problem.max_routes, -1)
        )

    def test_chromosome_and_operators_preserve_permutation(self):
        """Кроссовер OX и мутации Swap/Inversion сохраняют корректную перестановку без дубликатов."""
        p1 = create_random_chromosome(self.problem.n_points, self.problem.max_routes, self.rng)
        p2 = create_random_chromosome(self.problem.n_points, self.problem.max_routes, self.rng)

        self.assertEqual(set(p1), self.expected_genes)
        self.assertEqual(len(p1), len(self.expected_genes))

        c1, c2 = order_crossover(p1, p2, self.rng)
        self.assertEqual(set(c1), self.expected_genes)
        self.assertEqual(set(c2), self.expected_genes)
        self.assertEqual(len(c1), len(p1))
        self.assertEqual(len(c2), len(p2))

        m_swap = swap_mutation(c1, self.rng)
        m_inv = inversion_mutation(c2, self.rng)
        self.assertEqual(set(m_swap), self.expected_genes)
        self.assertEqual(set(m_inv), self.expected_genes)

    def test_repair_guarantees_feasibility_and_completeness(self):
        """Оператор ремонта устраняет любой перегруз и сохраняет все 20 точек."""
        # Все 20 точек в одном рейсе — гарантированный перегруз
        single_route = [list(range(1, self.problem.n_points + 1))]
        repaired = repair_routes(single_route, self.demands, self.problem.capacity)

        _, overload, is_feasible, loads, _ = evaluate_routes(
            repaired, self.dist_matrix, self.demands, self.problem.capacity
        )
        self.assertTrue(is_feasible)
        self.assertEqual(overload, 0)
        self.assertTrue(all(ld <= self.problem.capacity for ld in loads))

        visited = [pt for route in repaired for pt in route]
        self.assertEqual(sorted(visited), list(range(1, self.problem.n_points + 1)))

        # Проверка обратного кодирования
        encoded = encode_routes(repaired, self.problem.max_routes)
        if encoded is not None:
            self.assertEqual(set(encoded), self.expected_genes)

    def test_reproducibility(self):
        """Два запуска ГА с одинаковым seed дают идентичный результат."""
        cfg = replace(GA_REPAIR_INV, max_evals=1000)
        r1 = run_ga(123, self.problem, cfg, self.dist_matrix, self.demands)
        r2 = run_ga(123, self.problem, cfg, self.dist_matrix, self.demands)

        self.assertEqual(r1["best_f"], r2["best_f"])
        self.assertEqual(r1["routes"], r2["routes"])
        self.assertEqual(r1["history"], r2["history"])

    def test_budget_feasibility_and_monotonicity(self):
        """Проверка точного бюджета, допустимости итогового маршрута и монотонности."""
        cfg = replace(GA_PENALTY_INV, max_evals=1500)
        res = run_ga(77, self.problem, cfg, self.dist_matrix, self.demands)

        self.assertEqual(res["evals"], 1500)
        self.assertTrue(res["feasible"])

        dist, overload, is_feas, _, _ = evaluate_routes(
            res["routes"], self.dist_matrix, self.demands, self.problem.capacity
        )
        self.assertTrue(is_feas)
        self.assertEqual(overload, 0)
        self.assertAlmostEqual(dist, res["best_f"], places=6)

        visited = [pt for r in res["routes"] for pt in r]
        self.assertEqual(sorted(visited), list(range(1, self.problem.n_points + 1)))

    def test_ga_and_greedy_beat_random_search(self):
        """ГА и жадная эвристика уверенно обгоняют случайный поиск."""
        cfg = replace(GA_REPAIR_INV, max_evals=2000)
        ga_res = run_ga(100, self.problem, cfg, self.dist_matrix, self.demands)
        rs_res = run_random_feasible_search(100, self.problem, 2000, self.dist_matrix, self.demands)
        greedy_res = run_greedy_nearest_neighbor(self.problem, self.dist_matrix, self.demands)

        self.assertLess(ga_res["best_f"], rs_res["best_f"])
        self.assertLess(greedy_res["best_f"], rs_res["best_f"])
        self.assertTrue(greedy_res["feasible"])


if __name__ == "__main__":
    unittest.main(verbosity=2)