import json
import os
import numpy as np

from config import ProblemConfig


def generate_dataset(problem: ProblemConfig, filepath: str) -> dict:
    """Генерирует синтетические данные задачи с фиксированным seed и сохраняет в JSON."""
    rng = np.random.default_rng(problem.data_seed)

    depot = {
        "id": 0,
        "x": round(problem.area_size / 2.0, 2),
        "y": round(problem.area_size / 2.0, 2),
        "demand": 0,
    }

    points = []
    for i in range(1, problem.n_points + 1):
        x = round(float(rng.uniform(5.0, problem.area_size - 5.0)), 2)
        y = round(float(rng.uniform(5.0, problem.area_size - 5.0)), 2)
        # Объём отходов кратен 10 кг для реалистичности
        demand = int(rng.integers(problem.min_demand // 10, problem.max_demand // 10 + 1) * 10)
        points.append({"id": i, "x": x, "y": y, "demand": demand})

    dataset = {
        "variant": problem.variant,
        "data_seed": problem.data_seed,
        "capacity": problem.capacity,
        "max_routes": problem.max_routes,
        "depot": depot,
        "points": points,
    }

    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    return dataset


def load_or_create_dataset(problem: ProblemConfig, filepath: str) -> dict:
    """Загружает существующий датасет или создаёт новый."""
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    return generate_dataset(problem, filepath)


def build_problem_matrices(dataset: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Строит матрицу евклидовых расстояний, массив координат и массив объёмов отходов."""
    nodes = [dataset["depot"]] + dataset["points"]
    coords = np.array([[n["x"], n["y"]] for n in nodes], dtype=float)
    demands = np.array([n["demand"] for n in nodes], dtype=int)

    diff = coords[:, None, :] - coords[None, :, :]
    dist_matrix = np.sqrt(np.sum(diff ** 2, axis=-1))
    return dist_matrix, coords, demands