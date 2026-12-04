import time
import numpy as np

from config import ProblemConfig, GAConfig
from representation import (
    create_random_chromosome,
    evaluate_individual,
    evaluate_routes,
    decode_chromosome,
    repair_routes,
)
from operators import (
    tournament_selection,
    order_crossover,
    swap_mutation,
    inversion_mutation,
)


def run_ga(
    seed: int,
    problem: ProblemConfig,
    cfg: GAConfig,
    dist_matrix: np.ndarray,
    demands: np.ndarray,
) -> dict:
    """Один независимый запуск ГА при фиксированном бюджете вычислений."""
    rng = np.random.default_rng(seed)
    start_time = time.perf_counter()

    population: list[list[int]] = []
    fitness_list: list[float] = []

    best_feasible_dist = float("inf")
    best_feasible_routes: list[list[int]] | None = None
    best_overall_fit = float("inf")
    best_overall_routes: list[list[int]] = []

    evals = 0
    for _ in range(cfg.pop_size):
        chrom = create_random_chromosome(problem.n_points, problem.max_routes, rng)
        fit, dist, feasible, chrom, routes = evaluate_individual(
            chrom, dist_matrix, demands, problem.capacity, problem.max_routes,
            cfg.constraint_mode, cfg.penalty_coef
        )
        evals += 1
        population.append(chrom)
        fitness_list.append(fit)

        if fit < best_overall_fit:
            best_overall_fit = fit
            best_overall_routes = routes
        if feasible and dist < best_feasible_dist:
            best_feasible_dist = dist
            best_feasible_routes = routes

    fitness = np.array(fitness_list, dtype=float)
    history = [best_feasible_dist if best_feasible_routes is not None else best_overall_fit]
    evals_history = [evals]

    mutate_fn = inversion_mutation if cfg.mutation_type == "inversion" else swap_mutation

    while evals < cfg.max_evals:
        elite_indices = np.argsort(fitness)[: cfg.elitism_count]
        next_pop = [population[i].copy() for i in elite_indices]
        next_fit = [float(fitness[i]) for i in elite_indices]

        while len(next_pop) < cfg.pop_size and evals < cfg.max_evals:
            p1 = tournament_selection(population, fitness, cfg.tournament_k, rng)
            p2 = tournament_selection(population, fitness, cfg.tournament_k, rng)

            if rng.random() < cfg.crossover_prob:
                c1, c2 = order_crossover(p1, p2, rng)
            else:
                c1, c2 = p1.copy(), p2.copy()

            for child in (c1, c2):
                if len(next_pop) >= cfg.pop_size or evals >= cfg.max_evals:
                    break
                if rng.random() < cfg.mutation_prob:
                    child = mutate_fn(child, rng)

                fit, dist, feasible, child, routes = evaluate_individual(
                    child, dist_matrix, demands, problem.capacity, problem.max_routes,
                    cfg.constraint_mode, cfg.penalty_coef
                )
                evals += 1
                next_pop.append(child)
                next_fit.append(fit)

                if fit < best_overall_fit:
                    best_overall_fit = fit
                    best_overall_routes = routes
                if feasible and dist < best_feasible_dist:
                    best_feasible_dist = dist
                    best_feasible_routes = routes

        population = next_pop
        fitness = np.array(next_fit, dtype=float)
        history.append(best_feasible_dist if best_feasible_routes is not None else best_overall_fit)
        evals_history.append(evals)

    elapsed = time.perf_counter() - start_time
    is_feasible = best_feasible_routes is not None
    return {
        "seed": seed,
        "best_f": best_feasible_dist if is_feasible else best_overall_fit,
        "feasible": is_feasible,
        "routes": best_feasible_routes if is_feasible else best_overall_routes,
        "evals": evals,
        "time_sec": elapsed,
        "history": history,
        "evals_history": evals_history,
    }


def run_random_feasible_search(
    seed: int,
    problem: ProblemConfig,
    max_evals: int,
    dist_matrix: np.ndarray,
    demands: np.ndarray,
    init_step: int = 60,
    log_step: int = 58,
) -> dict:
    """Случайный допустимый поиск (с ремонтом) при том же бюджете вычислений."""
    rng = np.random.default_rng(seed)
    start_time = time.perf_counter()

    best_dist = float("inf")
    best_routes: list[list[int]] = []
    history: list[float] = []
    evals_history: list[int] = []

    for i in range(1, max_evals + 1):
        chrom = create_random_chromosome(problem.n_points, problem.max_routes, rng)
        routes = repair_routes(decode_chromosome(chrom), demands, problem.capacity)
        dist, _, _, _, _ = evaluate_routes(routes, dist_matrix, demands, problem.capacity)
        if dist < best_dist:
            best_dist = dist
            best_routes = routes

        if i == init_step or (i > init_step and (i - init_step) % log_step == 0):
            history.append(best_dist)
            evals_history.append(i)

    if not evals_history or evals_history[-1] != max_evals:
        history.append(best_dist)
        evals_history.append(max_evals)

    elapsed = time.perf_counter() - start_time
    return {
        "seed": seed,
        "best_f": best_dist,
        "feasible": True,
        "routes": best_routes,
        "evals": max_evals,
        "time_sec": elapsed,
        "history": history,
        "evals_history": evals_history,
    }


def run_greedy_nearest_neighbor(
    problem: ProblemConfig,
    dist_matrix: np.ndarray,
    demands: np.ndarray,
) -> dict:
    """Конструктивная жадная эвристика «ближайший сосед» с учётом грузоподъёмности."""
    start_time = time.perf_counter()
    unvisited = set(range(1, problem.n_points + 1))
    routes: list[list[int]] = []

    while unvisited:
        current_node = 0
        remaining_cap = problem.capacity
        route: list[int] = []

        while True:
            candidates = [p for p in unvisited if demands[p] <= remaining_cap]
            if not candidates:
                break
            next_node = min(candidates, key=lambda p: dist_matrix[current_node, p])
            route.append(next_node)
            unvisited.remove(next_node)
            remaining_cap -= int(demands[next_node])
            current_node = next_node

        routes.append(route)

    dist, _, feasible, _, _ = evaluate_routes(routes, dist_matrix, demands, problem.capacity)
    elapsed = time.perf_counter() - start_time
    return {
        "best_f": dist,
        "feasible": feasible,
        "routes": routes,
        "time_sec": elapsed,
    }