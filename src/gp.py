import copy
import random
import numpy as np 

class Node():
    def __init__ (self, value, children=None):
        self.value = value
        self.children = children if children is not None else []

    def size(self):
        return 1+ sum(child.size() for child in self.children)

    def depth(self):
        if not self.children:
            return 1
        return 1+ max(child.depth() for child in self.children)

    def to_lisp(self):
        if not self.children:
            if isinstance(self.value, float):
                return f"{self.value:.3f}"
            return str(self.value)
        args = " ".join(child.to_lisp() for child in self.children)
        return f"({self.value} {args})"

    def evaluate(self, env):
        if not self.children:
            if isinstance(self.value, str):
                return env[self.value]
            return np.full_like(env["x"], float(self.value))

        _, fn = FUNCTIONS[self.value]
        evaluated_children= [child.evaluate(env) for child in self.children]
        return fn(*evaluated_children)


def protected_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(b) < 1e-6, 1.0, a / b)

def step_fn(a):
    return np.where(a > 0, 1.0, 0.0)

def stripe_fn(a):
    return np.sin(a * np.pi * 4.0)

FUNCTIONS = {
    "+": (2, lambda a, b: a + b),
    "-": (2, lambda a, b: a - b),
    "*": (2, lambda a, b: a * b),
    "/": (2, protected_div),
    "sin": (1, np.sin),
    "cos": (1, np.cos),
    "abs": (1, np.abs),
    "step": (1, step_fn),
    "stripe": (1, stripe_fn),
}

TERMINALS = ["x", "y", "r", "theta"]

def make_grid(size=32):
    lin = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    X, Y = np.meshgrid(lin, lin)
    R = np.sqrt(X**2 + Y**2)
    Theta = np.arctan2(Y, X)
    return {"x": X, "y": Y, "r": R, "theta": Theta}

def tree_to_patch(tree, grid):
    z = tree.evaluate(grid)
    z = np.nan_to_num(z, nan=0.0, posinf=1.0, neginf=-1.0)
    c1 = (np.sin(z) +1.0) * 127.5
    c2 = (np.sin(z+2.094) + 1.0) * 127.5
    c3 = (np.sin(z+4.188) + 1.0) * 127.5
    patch = np.stack([c1, c2, c3], axis=-1)
    return np.clip(patch, 0, 255).astype(np.uint8)

def random_terminal():
    if random.random() < 0.8:
        return Node(random.choice(TERMINALS))
    return Node(round(random.uniform(-1.0, 1.0), 3))

def random_tree(max_depth=1, method="grow"):
    if max_depth <=1 or (method == "grow" and random.random() < 0.3):
        return random_terminal()

    func = random.choice(list(FUNCTIONS.keys()))
    arity, _ = FUNCTIONS[func]
    children = [random_tree(max_depth-1, method) for _ in range(arity)]
    return Node(func, children)

def get_all_nodes(node):
    nodes = [node]
    for child in node.children:
        nodes.extend(get_all_nodes(child))
    return nodes

def tournament_select(population, fitness, k=5):
    idxs = random.sample(range(len(population)), k)
    best_idx = min(idxs, key=lambda i: fitness[i])
    return copy.deepcopy(population[best_idx])

def crossover(parent1, parent2, max_depth=10):
    child1 = copy.deepcopy(parent1)
    donor = copy.deepcopy(random.choice(get_all_nodes(parent2)))
    target = random.choice(get_all_nodes(child1))

    target.value = donor.value
    target.children = donor.children

    if child1.depth() > max_depth:
        return copy.deepcopy(parent1)
    return child1

def mutate(tree, max_depth=10):
    mutant = copy.deepcopy(tree)
    target = random.choice(get_all_nodes(mutant))
    new_branch = random_tree(max_depth=3, method="grow")
    target.value = new_branch.value
    target.children = new_branch.children

    if mutant.depth() > max_depth:
        return copy.deepcopy(tree)
    return mutant