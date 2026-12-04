import numpy as np


def salomon_function(x: np.ndarray) -> float:
    """Целевая функция Саломона (минимизация)."""
    norm = np.sqrt(np.sum(x ** 2))
    return float(1.0 - np.cos(2.0 * np.pi * norm) + 0.1 * norm)


def initialize_population(
    pop_size: int,
    dim: int,
    low: float,
    high: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Равномерная инициализация популяции в допустимой области [low, high]."""
    return rng.uniform(low, high, size=(pop_size, dim))


def tournament_selection(
    population: np.ndarray,
    fitness: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Турнирная селекция размера k для задачи минимизации."""
    indices = rng.integers(0, len(population), size=k)
    best_idx = indices[np.argmin(fitness[indices])]
    return population[best_idx].copy()


def blx_alpha_crossover(
    p1: np.ndarray,
    p2: np.ndarray,
    alpha: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """BLX-alpha кроссинговер для вещественных векторов."""
    c_min = np.minimum(p1, p2)
    c_max = np.maximum(p1, p2)
    diff = c_max - c_min
    low_bound = c_min - alpha * diff
    high_bound = c_max + alpha * diff
    child1 = rng.uniform(low_bound, high_bound)
    child2 = rng.uniform(low_bound, high_bound)
    return child1, child2


def gaussian_mutation(
    individual: np.ndarray,
    prob: float,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Покоординатная гауссовская мутация с вероятностью prob и масштабом sigma."""
    mask = rng.random(individual.shape) < prob
    noise = rng.normal(0.0, sigma, size=individual.shape)
    return individual + mask * noise


def clip_bounds(individual: np.ndarray, low: float, high: float) -> np.ndarray:
    """Обработка выхода за границы области поиска методом обрезки."""
    return np.clip(individual, low, high)