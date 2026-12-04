from dataclasses import dataclass


@dataclass(frozen=True)
class ProblemConfig:
    """Параметры индивидуального варианта № 13 (функция Саломона)."""
    variant: int = 13
    dim: int = 6          # d = 5 + (13 mod 6)
    low: float = -100.0
    high: float = 100.0
    global_min: float = 0.0


@dataclass(frozen=True)
class GAConfig:
    """Гиперпараметры генетического алгоритма."""
    pop_size: int = 50
    max_evals: int = 10000
    tournament_k: int = 3
    crossover_prob: float = 0.85
    blx_alpha: float = 0.5
    mutation_prob: float = 0.2
    mutation_sigma: float = 5.0
    adaptive_mutation: bool = False
    min_sigma: float = 0.05
    elitism_count: int = 2


DEFAULT_PROBLEM = ProblemConfig()

# Конфигурация 1: базовый ГА (фиксированный масштаб мутации)
GA_FIXED_CONFIG = GAConfig(
    mutation_sigma=5.0,
    adaptive_mutation=False,
)

# Конфигурация 2: изменяется ровно один фактор — включается адаптивный масштаб мутации
GA_ADAPTIVE_CONFIG = GAConfig(
    mutation_sigma=5.0,
    adaptive_mutation=True,
)