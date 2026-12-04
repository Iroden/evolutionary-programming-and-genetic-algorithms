import numpy as np


def tournament_selection(
    population: list[list[int]],
    fitness: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> list[int]:
    """Турнирная селекция размера k (минимизация)."""
    indices = rng.integers(0, len(population), size=k)
    best_idx = indices[int(np.argmin(fitness[indices]))]
    return population[best_idx].copy()


def order_crossover(p1: list[int], p2: list[int], rng: np.random.Generator) -> tuple[list[int], list[int]]:
    """
    Order Crossover (OX) для перестановок с уникальными разделителями.
    Гарантирует отсутствие дубликатов и пропусков.
    """
    size = len(p1)
    a, b = sorted(rng.choice(size, size=2, replace=False))

    def _make_child(parent_a: list[int], parent_b: list[int]) -> list[int]:
        child = [None] * size
        segment = parent_a[a : b + 1]
        child[a : b + 1] = segment
        seg_set = set(segment)

        fill_values = [g for g in (parent_b[b + 1 :] + parent_b[: b + 1]) if g not in seg_set]
        pos = (b + 1) % size
        for val in fill_values:
            child[pos] = val
            pos = (pos + 1) % size
        return child  # type: ignore[return-value]

    return _make_child(p1, p2), _make_child(p2, p1)


def swap_mutation(chrom: list[int], rng: np.random.Generator) -> list[int]:
    """Мутация обменом двух случайных позиций (Swap)."""
    res = chrom.copy()
    i, j = rng.choice(len(res), size=2, replace=False)
    res[i], res[j] = res[j], res[i]
    return res


def inversion_mutation(chrom: list[int], rng: np.random.Generator) -> list[int]:
    """Мутация инверсией случайного сегмента (Inversion)."""
    res = chrom.copy()
    i, j = sorted(rng.choice(len(res), size=2, replace=False))
    res[i : j + 1] = reversed(res[i : j + 1])
    return res