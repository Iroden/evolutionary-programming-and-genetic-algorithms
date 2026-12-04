import time
import numpy as np

from config import ProblemConfig, GAConfig
from operators import (
    salomon_function,
    initialize_population,
    tournament_selection,
    blx_alpha_crossover,
    gaussian_mutation,
    clip_bounds,
)


def run_ga(seed: int, problem: ProblemConfig, cfg: GAConfig) -> dict:
    """Один независимый запуск ГА при фиксированном бюджете вычислений."""
    rng = np.random.default_rng(seed)
    start_time = time.perf_counter()

    population = initialize_population(
        cfg.pop_size, problem.dim, problem.low, problem.high, rng
    )
    fitness = np.array([salomon_function(ind) for ind in population])
    evals = cfg.pop_size

    best_idx = int(np.argmin(fitness))
    best_x = population[best_idx].copy()
    best_f = float(fitness[best_idx])

    history = [best_f]
    evals_history = [evals]

    while evals < cfg.max_evals:
        if cfg.adaptive_mutation:
            progress = min(evals / cfg.max_evals, 1.0)
            current_sigma = max(cfg.mutation_sigma * (0.01 ** progress), cfg.min_sigma)
        else:
            current_sigma = cfg.mutation_sigma

        # Элитизм: перенос лучших особей в следующее поколение
        elite_indices = np.argsort(fitness)[: cfg.elitism_count]
        next_population = [population[i].copy() for i in elite_indices]
        next_fitness = [fitness[i] for i in elite_indices]

        while len(next_population) < cfg.pop_size and evals < cfg.max_evals:
            p1 = tournament_selection(population, fitness, cfg.tournament_k, rng)
            p2 = tournament_selection(population, fitness, cfg.tournament_k, rng)

            if rng.random() < cfg.crossover_prob:
                c1, c2 = blx_alpha_crossover(p1, p2, cfg.blx_alpha, rng)
            else:
                c1, c2 = p1.copy(), p2.copy()

            for child in (c1, c2):
                if len(next_population) >= cfg.pop_size or evals >= cfg.max_evals:
                    break
                child = gaussian_mutation(child, cfg.mutation_prob, current_sigma, rng)
                child = clip_bounds(child, problem.low, problem.high)
                f_val = salomon_function(child)
                evals += 1

                next_population.append(child)
                next_fitness.append(f_val)

                if f_val < best_f:
                    best_f = f_val
                    best_x = child.copy()

        population = np.array(next_population)
        fitness = np.array(next_fitness)
        history.append(best_f)
        evals_history.append(evals)

    elapsed = time.perf_counter() - start_time
    return {
        "seed": seed,
        "best_f": best_f,
        "best_x": best_x,
        "evals": evals,
        "time_sec": elapsed,
        "history": history,
        "evals_history": evals_history,
    }


def run_random_search(
    seed: int,
    problem: ProblemConfig,
    max_evals: int,
    init_step: int = 50,
    log_step: int = 48,
) -> dict:
    """Базовый случайный поиск с тем же бюджетом вычислений функции."""
    rng = np.random.default_rng(seed)
    start_time = time.perf_counter()

    samples = rng.uniform(problem.low, problem.high, size=(max_evals, problem.dim))
    best_f = float("inf")
    best_x = None
    history = []
    evals_history = []

    for i, x in enumerate(samples, start=1):
        f_val = salomon_function(x)
        if f_val < best_f:
            best_f = f_val
            best_x = x.copy()

        if i == init_step or (i > init_step and (i - init_step) % log_step == 0):
            history.append(best_f)
            evals_history.append(i)

    if not evals_history or evals_history[-1] != max_evals:
        history.append(best_f)
        evals_history.append(max_evals)

    elapsed = time.perf_counter() - start_time
    return {
        "seed": seed,
        "best_f": best_f,
        "best_x": best_x,
        "evals": max_evals,
        "time_sec": elapsed,
        "history": history,
        "evals_history": evals_history,
    }