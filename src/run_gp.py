import json
import random
from pathlib import Path
import torch
import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

from evaluator import apply_patch, evaluate_batch
from gp import (
    crossover,
    make_grid,
    mutate,
    random_tree,
    tournament_select,
    tree_to_patch,
)



def evaluate_population(population, model, img, person_box, roi_box, grid, cache, parsimony_c=0.00005):
    to_eval_trees = []
    to_eval_patches = []

    
    for tree in population:
        lisp = tree.to_lisp()
        if lisp not in cache:
            cache[lisp] = None  
            to_eval_trees.append(lisp)
            to_eval_patches.append(tree_to_patch(tree, grid))


    if to_eval_patches:
        new_confs = evaluate_batch(model, img, person_box, roi_box, to_eval_patches)
        for lisp, conf in zip(to_eval_trees, new_confs):
            cache[lisp] = conf


    confs = []
    fitnesses = []
    for tree in population:
        conf = cache[tree.to_lisp()]
        fitness = conf + parsimony_c * tree.size()
        confs.append(conf)
        fitnesses.append(fitness)

    return confs, fitnesses


def run_gp_evolution(model, img, person_box, roi_box, grid, pop_size=80, generations=40):
    
    population = [
        random_tree(max_depth=4, method="grow" if i % 2 == 0 else "full")
        for i in range(pop_size)
    ]
    cache = {}
    history = {"best_conf": [], "best_fitness": [], "mean_fitness": [], "mean_size": []}
    best_tree = None
    best_conf = 1.0

    for gen in range(generations):
        confs, fitnesses = evaluate_population(
            population, model, img, person_box, roi_box, grid, cache
        )

        best_idx = int(np.argmin(fitnesses))
        if confs[best_idx] < best_conf:
            best_conf = confs[best_idx]
            best_tree = population[best_idx]

        history["best_conf"].append(confs[best_idx])
        history["best_fitness"].append(fitnesses[best_idx])
        history["mean_fitness"].append(float(np.mean(fitnesses)))
        history["mean_size"].append(float(np.mean([t.size() for t in population])))

        print(
            f"Gen {gen+1:02d}/{generations} | best_conf: {confs[best_idx]:.4f} | "
            f"best_fit: {fitnesses[best_idx]:.4f} | mean_size: {history['mean_size'][-1]:.1f}"
        )

        
        next_pop = [population[best_idx]]
        while len(next_pop) < pop_size:
            p1 = tournament_select(population, fitnesses, k=5)
            if random.random() < 0.8:
                p2 = tournament_select(population, fitnesses, k=5)
                child = crossover(p1, p2, max_depth=10)
            else:
                child = p1

            if random.random() < 0.15:
                child = mutate(child, max_depth=10)
            next_pop.append(child)

        population = next_pop

    return best_tree, best_conf, history


def run_random_search(model, img, person_box, roi_box, grid, total_evals=3200, pop_size=80):

    best_so_far = 1.0
    rs_history = []

    for _ in range(total_evals // pop_size):
        trees = [random_tree(max_depth=6, method="grow") for _ in range(pop_size)]
        patches = [tree_to_patch(t, grid) for t in trees]
        confs = evaluate_batch(model, img, person_box, roi_box, patches)
        best_so_far = min(best_so_far, min(confs))
        rs_history.append(best_so_far)

    return rs_history


def save_plots(img_name, info, img, best_tree, best_conf, history, rs_history, grid):
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    gens = range(1, len(history["best_conf"]) + 1)

    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

    ax1.plot(gens, history["best_conf"], label="GP Best Conf", linewidth=2)
    ax1.plot(gens, history["mean_fitness"], label="GP Mean Fitness", alpha=0.7)
    ax1.plot(gens, rs_history, "--", label="Random Search Best", linewidth=2)
    ax1.axhline(info["base_conf"], color="green", linestyle=":", label=f"Oryginał ({info['base_conf']:.3f})")
    ax1.axhline(info["black_conf"], color="black", linestyle=":", label=f"Czarny ROI ({info['black_conf']:.3f})")
    ax1.set_ylabel("Confidence / Fitness")
    ax1.set_title(f"Ewolucja GP vs Random Search — {img_name}")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(gens, history["mean_size"], color="purple", linewidth=2)
    ax2.set_xlabel("Pokolenie")
    ax2.set_ylabel("Średni rozmiar drzewa")
    ax2.set_title("Kontrola rozrostu drzew (Bloat)")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(results_dir / f"wykres_{Path(img_name).stem}.png", dpi=150)
    plt.close()

    
    black_img = apply_patch(img, info["roi_box"], np.zeros((32, 32, 3), dtype=np.uint8))
    gp_img = apply_patch(img, info["roi_box"], tree_to_patch(best_tree, grid))

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    titles = [
        f"Oryginał\nconf: {info['base_conf']:.3f}",
        f"Czarny ROI\nconf: {info['black_conf']:.3f}",
        f"Najlepsze GP (size={best_tree.size()})\nconf: {best_conf:.3f}",
    ]
    for ax, frame, title in zip(axes, [img, black_img, gp_img], titles):
        ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(results_dir / f"porownanie_{Path(img_name).stem}.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)

    with open("data/roi_data.json", "r") as f:
        roi_data = json.load(f)

    img_name = "1_scaled.jpg"  
    info = roi_data[img_name]
    img = cv2.imread(f"data/prepared/{img_name}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO("models/yolov8n.pt").to(device)
    grid = make_grid(32)

    best_tree, best_conf, history = run_gp_evolution(
        model, img, info["person_box"], info["roi_box"], grid
    )
    rs_history = run_random_search(
        model, img, info["person_box"], info["roi_box"], grid
    )

    print(f"\nNajlepszy wzór LISP: {best_tree.to_lisp()}")
    save_plots(img_name, info, img, best_tree, best_conf, history, rs_history, grid)