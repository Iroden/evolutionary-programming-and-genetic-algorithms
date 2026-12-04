from dataclasses import dataclass


@dataclass(frozen=True)
class ProblemConfig:
    """Параметры индивидуального варианта № 13 (CVRP: сбор бытовых отходов)."""
    variant: int = 13
    n_points: int = 20        # число точек сбора (по заданию: 15–25)
    capacity: int = 1000      # грузоподъёмность мусоровоза, кг
    max_routes: int = 8       # максимум рейсов (число разделителей = max_routes - 1)
    area_size: float = 100.0  # размер района [0, 100] x [0, 100]
    min_demand: int = 120     # минимальный объём отходов в точке, кг
    max_demand: int = 300     # максимальный объём отходов в точке, кг
    data_seed: int = 42       # фиксированный seed для генерации датасета


@dataclass(frozen=True)
class GAConfig:
    """Гиперпараметры генетического алгоритма."""
    pop_size: int = 60
    max_evals: int = 10000
    tournament_k: int = 3
    crossover_prob: float = 0.85
    mutation_prob: float = 0.25
    elitism_count: int = 2
    constraint_mode: str = "repair"   # "penalty" или "repair"
    penalty_coef: float = 5.0         # штраф за 1 кг перегруза (для режима "penalty")
    mutation_type: str = "inversion"  # "inversion" или "swap"


DEFAULT_PROBLEM = ProblemConfig()

# Эксперимент 1: Штрафы + мутация Inversion
GA_PENALTY_INV = GAConfig(
    constraint_mode="penalty",
    mutation_type="inversion",
)

# Эксперимент 2: Ремонт + мутация Inversion (меняется только способ обработки ограничений)
GA_REPAIR_INV = GAConfig(
    constraint_mode="repair",
    mutation_type="inversion",
)

# Эксперимент 3: Ремонт + мутация Swap (меняется только оператор мутации относительно Эксп. 2)
GA_REPAIR_SWAP = GAConfig(
    constraint_mode="repair",
    mutation_type="swap",
)