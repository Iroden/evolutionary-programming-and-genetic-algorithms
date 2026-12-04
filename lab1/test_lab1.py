import unittest
from dataclasses import replace
import numpy as np

from config import DEFAULT_PROBLEM, GA_FIXED_CONFIG, GA_ADAPTIVE_CONFIG
from operators import (
    salomon_function,
    initialize_population,
    tournament_selection,
    blx_alpha_crossover,
    gaussian_mutation,
    clip_bounds,
)
from algorithms import run_ga, run_random_search


class TestLab1Salomon(unittest.TestCase):
    def setUp(self):
        self.problem = DEFAULT_PROBLEM
        self.rng = np.random.default_rng(42)

    def test_salomon_known_values(self):
        """Проверка теоретического минимума и симметрии функции Саломона."""
        zero = np.zeros(self.problem.dim)
        self.assertAlmostEqual(salomon_function(zero), 0.0, places=10)

        unit_x = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        unit_y = np.array([0.0, -1.0, 0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(salomon_function(unit_x), 0.1, places=10)
        self.assertAlmostEqual(salomon_function(unit_x), salomon_function(unit_y), places=10)

    def test_bounds_and_initialization(self):
        """Инициализация и обрезка удерживают особи в [-100, 100]."""
        pop = initialize_population(50, self.problem.dim, self.problem.low, self.problem.high, self.rng)
        self.assertEqual(pop.shape, (50, self.problem.dim))
        self.assertTrue(np.all(pop >= self.problem.low))
        self.assertTrue(np.all(pop <= self.problem.high))

        out_of_bounds = np.array([-150.0, 200.0, 0.0, -100.1, 100.1, 50.0])
        clipped = clip_bounds(out_of_bounds, self.problem.low, self.problem.high)
        self.assertTrue(np.all(clipped >= self.problem.low))
        self.assertTrue(np.all(clipped <= self.problem.high))

    def test_crossover_and_mutation(self):
        """Проверка базовых свойств BLX-alpha и гауссовской мутации."""
        p1 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        p2 = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
        c1, c2 = blx_alpha_crossover(p1, p2, alpha=0.0, rng=self.rng)
        self.assertTrue(np.all((c1 >= 0.0) & (c1 <= 10.0)))
        self.assertTrue(np.all((c2 >= 0.0) & (c2 <= 10.0)))

        # При вероятности 0 мутация не меняет вектор
        no_mut = gaussian_mutation(p2, prob=0.0, sigma=5.0, rng=self.rng)
        np.testing.assert_array_equal(no_mut, p2)

        # При вероятности 1 мутация меняет все координаты
        full_mut = gaussian_mutation(p2, prob=1.0, sigma=5.0, rng=self.rng)
        self.assertTrue(np.all(full_mut != p2))

    def test_reproducibility(self):
        """Два запуска с одинаковым seed дают абсолютно одинаковый результат."""
        cfg = replace(GA_ADAPTIVE_CONFIG, max_evals=1000)
        res1 = run_ga(seed=123, problem=self.problem, cfg=cfg)
        res2 = run_ga(seed=123, problem=self.problem, cfg=cfg)

        self.assertEqual(res1["best_f"], res2["best_f"])
        np.testing.assert_array_equal(res1["best_x"], res2["best_x"])
        self.assertEqual(res1["history"], res2["history"])

    def test_budget_monotonicity_and_validity(self):
        """Проверка бюджета вычислений, монотонности сходимости и корректности best_x."""
        cfg = replace(GA_FIXED_CONFIG, max_evals=1500)
        res = run_ga(seed=77, problem=self.problem, cfg=cfg)

        self.assertEqual(res["evals"], 1500)
        self.assertTrue(np.all(res["best_x"] >= self.problem.low))
        self.assertTrue(np.all(res["best_x"] <= self.problem.high))
        self.assertAlmostEqual(salomon_function(res["best_x"]), res["best_f"], places=10)

        # История лучшего значения не должна возрастать
        hist = res["history"]
        for i in range(len(hist) - 1):
            self.assertLessEqual(hist[i + 1], hist[i])

    def test_ga_beats_random_search(self):
        """ГА должен уверенно обгонять случайный поиск при равном бюджете."""
        cfg = replace(GA_ADAPTIVE_CONFIG, max_evals=3000)
        ga_res = run_ga(seed=100, problem=self.problem, cfg=cfg)
        rs_res = run_random_search(seed=100, problem=self.problem, max_evals=3000)
        self.assertLess(ga_res["best_f"], rs_res["best_f"])


if __name__ == "__main__":
    unittest.main(verbosity=2)