import numpy as np


def create_random_chromosome(n_points: int, max_routes: int, rng: np.random.Generator) -> list[int]:
    """Создаёт случайную перестановку точек (1..n_points) и разделителей (-1..-(max_routes-1))."""
    genes = list(range(1, n_points + 1)) + list(range(-1, -(max_routes), -1))
    rng.shuffle(genes)
    return genes


def decode_chromosome(chrom: list[int]) -> list[list[int]]:
    """Декодирует перестановку с разделителями в список непустых рейсов."""
    routes: list[list[int]] = []
    current: list[int] = []
    for gene in chrom:
        if gene < 0:
            if current:
                routes.append(current)
                current = []
        else:
            current.append(gene)
    if current:
        routes.append(current)
    return routes


def repair_routes(routes: list[list[int]], demands: np.ndarray, capacity: int) -> list[list[int]]:
    """
    Оператор ремонта: если в рейсе превышена грузоподъёмность,
    разбивает его на допустимые подрейсы с заездом в депо.
    """
    repaired: list[list[int]] = []
    for route in routes:
        sub_route: list[int] = []
        load = 0
        for pt in route:
            d = int(demands[pt])
            if load + d > capacity and sub_route:
                repaired.append(sub_route)
                sub_route = [pt]
                load = d
            else:
                sub_route.append(pt)
                load += d
        if sub_route:
            repaired.append(sub_route)
    return repaired


def encode_routes(routes: list[list[int]], max_routes: int) -> list[int] | None:
    """Упаковывает список рейсов обратно в хромосому, если число рейсов <= max_routes."""
    if len(routes) > max_routes:
        return None
    chrom: list[int] = []
    delim_id = -1
    for i, route in enumerate(routes):
        chrom.extend(route)
        if i < len(routes) - 1:
            chrom.append(delim_id)
            delim_id -= 1
    # Добавляем неиспользованные разделители в конец
    while delim_id >= -(max_routes - 1):
        chrom.append(delim_id)
        delim_id -= 1
    return chrom


def evaluate_routes(
    routes: list[list[int]],
    dist_matrix: np.ndarray,
    demands: np.ndarray,
    capacity: int,
) -> tuple[float, int, bool, list[int], list[float]]:
    """Вычисляет общую длину, суммарный перегруз, допустимость, загрузки и длины рейсов."""
    total_dist = 0.0
    total_overload = 0
    route_loads: list[int] = []
    route_dists: list[float] = []

    for route in routes:
        if not route:
            continue
        load = int(sum(demands[p] for p in route))
        if load > capacity:
            total_overload += load - capacity

        d = float(dist_matrix[0, route[0]])
        for i in range(len(route) - 1):
            d += float(dist_matrix[route[i], route[i + 1]])
        d += float(dist_matrix[route[-1], 0])

        total_dist += d
        route_loads.append(load)
        route_dists.append(d)

    is_feasible = total_overload == 0
    return total_dist, total_overload, is_feasible, route_loads, route_dists


def evaluate_individual(
    chrom: list[int],
    dist_matrix: np.ndarray,
    demands: np.ndarray,
    capacity: int,
    max_routes: int,
    constraint_mode: str,
    penalty_coef: float,
) -> tuple[float, float, bool, list[int], list[list[int]]]:
    """
    Оценивает особь в режиме 'penalty' или 'repair'.
    Возвращает: (fitness, pure_distance, is_feasible, possibly_repaired_chrom, routes).
    """
    routes = decode_chromosome(chrom)

    if constraint_mode == "repair":
        routes = repair_routes(routes, demands, capacity)
        repaired_chrom = encode_routes(routes, max_routes)
        if repaired_chrom is not None:
            chrom = repaired_chrom
        dist, overload, is_feasible, _, _ = evaluate_routes(routes, dist_matrix, demands, capacity)
        return dist, dist, is_feasible, chrom, routes

    # Режим 'penalty'
    dist, overload, is_feasible, _, _ = evaluate_routes(routes, dist_matrix, demands, capacity)
    fitness = dist + penalty_coef * overload
    return fitness, dist, is_feasible, chrom, routes