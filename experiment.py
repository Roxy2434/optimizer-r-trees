"""Reproduce the optimizer runs used in the R trees presentation."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'trees.csv'
INITIAL_WEIGHTS = np.array([-0.9, 1.35])
EPOCHS = 192
BASE_LR = 0.10
EPSILON = 1e-8
SEED = 42


@dataclass
class Run:
    weights: np.ndarray
    loss: np.ndarray
    gradient: np.ndarray
    effective_rate: np.ndarray
    base_rate: np.ndarray
    batch_size: np.ndarray
    samples_seen: np.ndarray


def load_trees(path=DATA):
    """Return centered features [Height / 5, Girth / 2] and target Volume / 10."""
    data = np.genfromtxt(path, delimiter=',', names=True)
    x = np.column_stack([data['Height'] / 5, data['Girth'] / 2])
    y = data['Volume'] / 10
    return x - x.mean(axis=0), y - y.mean()


def squared_loss(x, y, w):
    return float(0.5 * np.mean((x @ w - y) ** 2))


def epoch_orders(n, epochs=EPOCHS, seed=SEED):
    """Shuffle each epoch using the same deterministic Fisher–Yates as the slides."""
    state = seed
    for _ in range(epochs):
        order = list(range(n))
        for i in range(n - 1, 0, -1):
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            j = state * (i + 1) // (1 << 32)
            order[i], order[j] = order[j], order[i]
        yield np.array(order)


def base_rate(epoch, epochs=EPOCHS):
    """Keep η at 0.10 for 70% of the run, then decay it to 0.001."""
    if epochs <= 1:
        return BASE_LR
    progress = np.clip((epoch / (epochs - 1) - 0.7) / 0.3, 0, 1)
    return BASE_LR * 0.01 ** progress


def train(x, y, batch_size, adaptive=False, epochs=EPOCHS):
    """Run GD/SGD with the given batch size, or AdaGrad with per-weight rates."""
    if not 1 <= batch_size <= len(y):
        raise ValueError('batch_size must be between 1 and the number of samples')
    w = INITIAL_WEIGHTS.copy()
    accumulated = np.zeros(x.shape[1])
    rows = [(w.copy(), squared_loss(x, y, w), np.full_like(w, np.nan), np.full_like(w, BASE_LR), BASE_LR, 0, 0)]
    seen = 0
    for epoch, order in enumerate(epoch_orders(len(y), epochs)):
        if batch_size == len(y):
            order = np.arange(len(y))
        eta = base_rate(epoch, epochs)
        for start in range(0, len(y), batch_size):
            batch = order[start:start + batch_size]
            xb, yb = x[batch], y[batch]
            gradient = xb.T @ (xb @ w - yb) / len(batch)
            if adaptive:
                accumulated += gradient ** 2
                effective = eta / (np.sqrt(accumulated) + EPSILON)
            else:
                effective = np.full_like(w, eta)
            w -= effective * gradient
            seen += len(batch)
            rows.append((w.copy(), squared_loss(x,y,w), gradient, effective, eta, len(batch), seen))
    return Run(*(np.asarray(column) for column in zip(*rows)))


def experiment(path=DATA):
    x, y = load_trees(path)
    optimum = np.linalg.lstsq(x, y, rcond=None)[0]
    runs = {
        'GD': train(x,y,len(y)),
        'SGD': train(x,y,1),
        'Mini-batch': train(x,y,16),
        'AdaGrad': train(x,y,16,adaptive=True),
    }
    return x, y, optimum, runs


def summary(runs, optimum):
    return [
        (name, len(run.loss)-1, int(run.samples_seen[-1]), run.loss[-1], np.linalg.norm(run.weights[-1]-optimum))
        for name,run in runs.items()
    ]


if __name__ == '__main__':
    x, y, optimum, runs = experiment()
    print(f'OLS loss: {squared_loss(x,y,optimum):.8f}')
    for name,updates,samples,loss,gap in summary(runs,optimum):
        print(f'{name:10} updates={updates:4} samples={samples} loss={loss:.8f} distance={gap:.6f}')
