import argparse
import csv
import os
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt

from config import DEFAULT_PROBLEM, GA_FIXED_CONFIG, GA_ADAPTIVE_CONFIG
from algorithms import run_ga, run_random_search


def print_summary(name: str, runs: list[dict]) -> None:
    vals = np.array([r["best_f"] for r in runs])
    times = np.array([r["time_sec"] for r in runs])
    best_run = min(runs, key=lambda r: r["best_f"])

    print(f"\n=== {name} ({len(runs)} запусков) ===")
    print(f"  Лучшее (min):     {np.min(vals):.6f} (seed={best_run['seed']})")
    print(f"  Среднее (mean):   {np.mean(vals):.6f}")
    print(f"  Медиана (median): {np.median(vals):.6f}")
    print(f"  Стд. откл. (std): {np.std(vals, ddof=1):.6f}")
    print(f"  Худшее (max):     {np.max(vals):.6f}")
    print(f"  Среднее время:    {np.mean(times):.4f} сек")
    coords = ", ".join(f"{v:.4f}" for v in best_run["best_x"])
    print(f"  Лучший вектор x*: [{coords}]")


def save_csv(filepath: str, experiments: list[tuple[str, list[dict]]]) -> None:
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "seed", "best_f", "evals", "time_sec"])
        for label, runs in experiments:
            for r in runs:
                writer.writerow([
                    label,
                    r["seed"],
                    f"{r['best_f']:.6f}",
                    r["evals"],
                    f"{r['time_sec']:.4f}",
                ])


def plot_results(
    filepath: str,
    ga_fixed: list[dict],
    ga_adaptive: list[dict],
    rs_runs: list[dict],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # График 1: сходимость адаптивного ГА по поколениям (min / mean / max)
    hist_adapt = np.array([r["history"] for r in ga_adaptive])
    gens = np.arange(hist_adapt.shape[1])

    axes[0].plot(gens, np.mean(hist_adapt, axis=0), label="Среднее", color="#1f77b4", linewidth=2)
    axes[0].plot(gens, np.min(hist_adapt, axis=0), label="Минимум (лучший)", color="#2ca02c", linestyle="--", linewidth=1.3)
    axes[0].plot(gens, np.max(hist_adapt, axis=0), label="Максимум (худший)", color="#d62728", linestyle=":", linewidth=1.3)
    axes[0].fill_between(
        gens,
        np.min(hist_adapt, axis=0),
        np.max(hist_adapt, axis=0),
        color="#1f77b4",
        alpha=0.15,
    )
    axes[0].set_title(f"Сходимость ГА с адаптивной мутацией ({len(ga_adaptive)} запусков)")
    axes[0].set_xlabel("Поколение")
    axes[0].set_ylabel("Лучшее значение f(x)")
    axes[0].grid(True, linestyle="--", alpha=0.6)
    axes[0].legend()

    # График 2: сравнение средних траекторий по числу вычислений функции
    evals_axis = np.array(ga_adaptive[0]["evals_history"])
    hist_fixed = np.array([r["history"] for r in ga_fixed])
    hist_rs = np.array([r["history"] for r in rs_runs])

    axes[1].plot(evals_axis, np.mean(hist_fixed, axis=0), label="ГА (фикс. sigma=5.0)", linewidth=2)
    axes[1].plot(evals_axis, np.mean(hist_adapt, axis=0), label="ГА (адаптивная sigma: 5.0 -> 0.05)", linewidth=2)
    axes[1].plot(evals_axis, np.mean(hist_rs, axis=0), label="Случайный поиск (Random Search)", linestyle="--", linewidth=2)
    axes[1].set_title(f"Сравнение методов (среднее по {len(ga_adaptive)} запускам)")
    axes[1].set_xlabel("Число вычислений целевой функции")
    axes[1].set_ylabel("Среднее лучшее значение f(x)")
    axes[1].grid(True, linestyle="--", alpha=0.6)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Лабораторная работа № 1 (вариант 13): оптимизация функции Саломона ГА."
    )
    parser.add_argument("--runs", type=int, default=20, help="Число независимых запусков (по умолчанию 20).")
    parser.add_argument("--seed", type=int, default=100, help="Начальный seed генератора (по умолчанию 100).")
    parser.add_argument("--evals", type=int, default=10000, help="Бюджет вычислений фитнес-функции (по умолчанию 10000).")
    parser.add_argument("--out-dir", type=str, default="results", help="Папка для сохранения CSV и графиков.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    problem = DEFAULT_PROBLEM
    cfg_fixed = replace(GA_FIXED_CONFIG, max_evals=args.evals)
    cfg_adaptive = replace(GA_ADAPTIVE_CONFIG, max_evals=args.evals)

    seeds = [args.seed + i for i in range(args.runs)]
    step = cfg_fixed.pop_size - cfg_fixed.elitism_count

    ga_fixed = [run_ga(s, problem, cfg_fixed) for s in seeds]
    ga_adaptive = [run_ga(s, problem, cfg_adaptive) for s in seeds]
    rs_runs = [
        run_random_search(s, problem, args.evals, init_step=cfg_fixed.pop_size, log_step=step)
        for s in seeds
    ]

    print_summary("ГА (фиксированная мутация, sigma=5.0)", ga_fixed)
    print_summary("ГА (адаптивная мутация, 5.0 -> 0.05)", ga_adaptive)
    print_summary("Случайный поиск (Random Search)", rs_runs)

    csv_path = os.path.join(args.out_dir, "results_lab1_v13.csv")
    plot_path = os.path.join(args.out_dir, "convergence_lab1_v13.png")

    save_csv(
        csv_path,
        [
            ("GA_fixed", ga_fixed),
            ("GA_adaptive", ga_adaptive),
            ("RandomSearch", rs_runs),
        ],
    )
    plot_results(plot_path, ga_fixed, ga_adaptive, rs_runs)

    print(f"\nГотово! Результаты сохранены в '{csv_path}' и '{plot_path}'.")


if __name__ == "__main__":
    main()