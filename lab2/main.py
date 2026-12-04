import argparse
import csv
import os
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt

from config import DEFAULT_PROBLEM, GA_PENALTY_INV, GA_REPAIR_INV, GA_REPAIR_SWAP
from data_gen import load_or_create_dataset, build_problem_matrices
from representation import create_random_chromosome, decode_chromosome, repair_routes, evaluate_routes
from algorithms import run_ga, run_random_feasible_search, run_greedy_nearest_neighbor


def print_examples(problem, dist_matrix, demands) -> None:
    """Выводит по 2 примера допустимых и недопустимых решений (требование методички)."""
    rng = np.random.default_rng(777)
    feasible_ex, infeasible_ex = [], []

    while len(feasible_ex) < 2 or len(infeasible_ex) < 2:
        chrom = create_random_chromosome(problem.n_points, problem.max_routes, rng)
        routes = decode_chromosome(chrom)
        dist, overload, is_feas, loads, _ = evaluate_routes(routes, dist_matrix, demands, problem.capacity)

        if not is_feas and len(infeasible_ex) < 2:
            infeasible_ex.append((routes, dist, overload, loads))
        if len(feasible_ex) < 2:
            rep = repair_routes(routes, demands, problem.capacity)
            r_dist, r_ov, _, r_loads, _ = evaluate_routes(rep, dist_matrix, demands, problem.capacity)
            feasible_ex.append((rep, r_dist, r_ov, r_loads))

    print("\n================ ПРИМЕРЫ РЕШЕНИЙ ================")
    for idx, (routes, dist, ov, loads) in enumerate(feasible_ex, 1):
        print(f"Допустимое решение #{idx}: длина={dist:.2f}, перегруз={ov} кг, рейсов={len(routes)}, загрузки={loads}")
    for idx, (routes, dist, ov, loads) in enumerate(infeasible_ex, 1):
        print(f"Недопустимое решение #{idx}: длина={dist:.2f}, перегруз={ov} кг, рейсов={len(routes)}, загрузки={loads}")


def print_summary(name: str, runs: list[dict]) -> None:
    vals = np.array([r["best_f"] for r in runs])
    times = np.array([r["time_sec"] for r in runs])
    feas_rate = 100.0 * sum(1 for r in runs if r["feasible"]) / len(runs)
    best_run = min(runs, key=lambda r: r["best_f"])

    print(f"\n=== {name} ({len(runs)} запусков) ===")
    print(f"  Доля допустимых:  {feas_rate:.1f}%")
    print(f"  Лучшее (min):     {np.min(vals):.2f} (seed={best_run['seed']})")
    print(f"  Среднее (mean):   {np.mean(vals):.2f}")
    print(f"  Медиана (median): {np.median(vals):.2f}")
    print(f"  Стд. откл. (std): {np.std(vals, ddof=1):.2f}")
    print(f"  Худшее (max):     {np.max(vals):.2f}")
    print(f"  Среднее время:    {np.mean(times):.4f} сек")


def print_best_route_table(best_run: dict, dist_matrix: np.ndarray, demands: np.ndarray, capacity: int) -> None:
    routes = best_run["routes"]
    total_dist, _, _, loads, dists = evaluate_routes(routes, dist_matrix, demands, capacity)
    print("\n================ ЛУЧШИЙ НАЙДЕННЫЙ МАРШРУТ ================")
    print(f"Суммарная длина: {total_dist:.2f} | Число рейсов: {len(routes)} | Вместимость: {capacity} кг")
    print(f"{'Рейс':<6} | {'Загрузка (кг)':<15} | {'Длина':<8} | Маршрут (0 = депо)")
    print("-" * 75)
    for i, (r, ld, ds) in enumerate(zip(routes, loads, dists), 1):
        path_str = " -> ".join(["0"] + [str(p) for p in r] + ["0"])
        print(f"#{i:<5} | {ld:>4} / {capacity:<8} | {ds:>8.2f} | {path_str}")


def save_csv(filepath: str, experiments: list[tuple[str, list[dict]]]) -> None:
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "seed", "best_distance", "feasible", "n_routes", "evals", "time_sec"])
        for label, runs in experiments:
            for r in runs:
                writer.writerow([
                    label,
                    r["seed"],
                    f"{r['best_f']:.4f}",
                    r["feasible"],
                    len(r["routes"]),
                    r["evals"],
                    f"{r['time_sec']:.4f}",
                ])


def plot_convergence(
    filepath: str,
    ga_pen: list[dict],
    ga_rep_inv: list[dict],
    ga_rep_swap: list[dict],
    rs_runs: list[dict],
    greedy_dist: float,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # График 1: Min / Mean / Max для лучшего ГА (Repair + Inversion)
    hist_best = np.array([r["history"] for r in ga_rep_inv])
    gens = np.arange(hist_best.shape[1])
    axes[0].plot(gens, np.mean(hist_best, axis=0), label="Среднее", color="#1f77b4", linewidth=2)
    axes[0].plot(gens, np.min(hist_best, axis=0), label="Минимум", color="#2ca02c", linestyle="--", linewidth=1.3)
    axes[0].plot(gens, np.max(hist_best, axis=0), label="Максимум", color="#d62728", linestyle=":", linewidth=1.3)
    axes[0].fill_between(gens, np.min(hist_best, axis=0), np.max(hist_best, axis=0), color="#1f77b4", alpha=0.15)
    axes[0].set_title(f"Сходимость ГА (Ремонт + Inversion, {len(ga_rep_inv)} запусков)")
    axes[0].set_xlabel("Поколение")
    axes[0].set_ylabel("Суммарная длина маршрута")
    axes[0].grid(True, linestyle="--", alpha=0.6)
    axes[0].legend()

    # График 2: Сравнение всех методов по числу вычислений
    evals_axis = np.array(ga_rep_inv[0]["evals_history"])
    axes[1].plot(evals_axis, np.mean([r["history"] for r in ga_pen], axis=0), label="ГА (Штрафы + Inversion)", linewidth=2)
    axes[1].plot(evals_axis, np.mean(hist_best, axis=0), label="ГА (Ремонт + Inversion)", linewidth=2)
    axes[1].plot(evals_axis, np.mean([r["history"] for r in ga_rep_swap], axis=0), label="ГА (Ремонт + Swap)", linewidth=2)
    axes[1].plot(evals_axis, np.mean([r["history"] for r in rs_runs], axis=0), label="Случайный допустимый поиск", linestyle="--", linewidth=1.8)
    axes[1].axhline(greedy_dist, color="black", linestyle="-.", linewidth=1.5, label=f"Жадная эвристика ({greedy_dist:.1f})")
    axes[1].set_title(f"Сравнение методов (среднее по {len(ga_rep_inv)} запускам)")
    axes[1].set_xlabel("Число вычислений целевой функции")
    axes[1].set_ylabel("Средняя лучшая длина маршрута")
    axes[1].grid(True, linestyle="--", alpha=0.6)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close(fig)


def plot_best_route(
    filepath: str,
    routes: list[list[int]],
    coords: np.ndarray,
    demands: np.ndarray,
    dist_matrix: np.ndarray,
    capacity: int,
) -> None:
    """Строит карту-схему лучшего маршрута сбора отходов."""
    total_dist, _, _, loads, dists = evaluate_routes(routes, dist_matrix, demands, capacity)
    fig, ax = plt.subplots(figsize=(9, 8))
    cmap = plt.get_cmap("tab10")

    for idx, (route, ld, ds) in enumerate(zip(routes, loads, dists)):
        color = cmap(idx % 10)
        path = [0] + route + [0]
        xs = coords[path, 0]
        ys = coords[path, 1]
        ax.plot(xs, ys, "-o", color=color, linewidth=2, markersize=6,
                label=f"Рейс #{idx + 1}: {ld}/{capacity} кг, L={ds:.1f}")

    # Депо
    ax.scatter(coords[0, 0], coords[0, 1], c="black", marker="s", s=160, zorder=5, label="Депо (база)")

    # Подписи точек (номер и объём отходов)
    for i in range(1, len(coords)):
        ax.annotate(
            f"{i} ({demands[i]}кг)",
            (coords[i, 0], coords[i, 1]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
        )

    ax.set_title(f"Лучший маршрут сбора отходов (длина = {total_dist:.2f}, рейсов = {len(routes)})")
    ax.set_xlabel("Координата X")
    ax.set_ylabel("Координата Y")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Лабораторная работа № 2 (вариант 13): CVRP.")
    parser.add_argument("--runs", type=int, default=20, help="Число независимых запусков (по умолчанию 20).")
    parser.add_argument("--seed", type=int, default=100, help="Начальный seed (по умолчанию 100).")
    parser.add_argument("--evals", type=int, default=10000, help="Бюджет вычислений (по умолчанию 10000).")
    parser.add_argument("--out-dir", type=str, default="results", help="Папка для результатов.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    problem = DEFAULT_PROBLEM
    dataset_path = os.path.join(args.out_dir, "dataset_v13.json")
    dataset = load_or_create_dataset(problem, dataset_path)
    dist_matrix, coords, demands = build_problem_matrices(dataset)

    print(f"Датасет: {problem.n_points} точек, суммарные отходы = {int(np.sum(demands))} кг, "
          f"вместимость = {problem.capacity} кг.")
    print_examples(problem, dist_matrix, demands)

    seeds = [args.seed + i for i in range(args.runs)]
    cfg_pen = replace(GA_PENALTY_INV, max_evals=args.evals)
    cfg_rep_inv = replace(GA_REPAIR_INV, max_evals=args.evals)
    cfg_rep_swap = replace(GA_REPAIR_SWAP, max_evals=args.evals)
    step = cfg_rep_inv.pop_size - cfg_rep_inv.elitism_count

    ga_pen = [run_ga(s, problem, cfg_pen, dist_matrix, demands) for s in seeds]
    ga_rep_inv = [run_ga(s, problem, cfg_rep_inv, dist_matrix, demands) for s in seeds]
    ga_rep_swap = [run_ga(s, problem, cfg_rep_swap, dist_matrix, demands) for s in seeds]
    rs_runs = [
        run_random_feasible_search(s, problem, args.evals, dist_matrix, demands, cfg_rep_inv.pop_size, step)
        for s in seeds
    ]
    greedy_res = run_greedy_nearest_neighbor(problem, dist_matrix, demands)

    print_summary("ГА (Штрафы + Inversion)", ga_pen)
    print_summary("ГА (Ремонт + Inversion)", ga_rep_inv)
    print_summary("ГА (Ремонт + Swap)", ga_rep_swap)
    print_summary("Случайный допустимый поиск", rs_runs)
    print(f"\n=== Жадная эвристика (Nearest Neighbor) ===")
    print(f"  Длина маршрута: {greedy_res['best_f']:.2f} (рейсов: {len(greedy_res['routes'])})")

    # Находим абсолютно лучшее допустимое решение среди всех прогонов ГА
    all_ga = [r for r in (ga_pen + ga_rep_inv + ga_rep_swap) if r["feasible"]]
    best_overall = min(all_ga, key=lambda r: r["best_f"])
    print_best_route_table(best_overall, dist_matrix, demands, problem.capacity)

    csv_path = os.path.join(args.out_dir, "results_lab2_v13.csv")
    conv_path = os.path.join(args.out_dir, "convergence_lab2_v13.png")
    map_path = os.path.join(args.out_dir, "best_route_lab2_v13.png")

    save_csv(csv_path, [
        ("GA_Penalty_Inversion", ga_pen),
        ("GA_Repair_Inversion", ga_rep_inv),
        ("GA_Repair_Swap", ga_rep_swap),
        ("RandomSearch_Feasible", rs_runs),
    ])
    plot_convergence(conv_path, ga_pen, ga_rep_inv, ga_rep_swap, rs_runs, greedy_res["best_f"])
    plot_best_route(map_path, best_overall["routes"], coords, demands, dist_matrix, problem.capacity)

    print(f"\nГотово! Файлы сохранены в '{args.out_dir}/':")
    print(f"  - dataset_v13.json")
    print(f"  - results_lab2_v13.csv")
    print(f"  - convergence_lab2_v13.png")
    print(f"  - best_route_lab2_v13.png")


if __name__ == "__main__":
    main()