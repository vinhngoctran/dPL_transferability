"""Shuffled complex evolution (SCE-UA; Duan et al., 1993) for many cells at once.

Each cell is a separate search on the unit cube with its own evaluation limit. The
order of reflection, contraction and random replacement follows the MATLAB code of
Q. Duan. Cells are handled together only to use batched surrogate evaluations.
"""

import numpy as np


def search(
    objective,
    initial,
    *,
    seed=0,
    max_evaluations=10000,
    complexes=5,
    kstop=10,
    pcent=0.1,
    peps=1e-5,
):
    """Minimize objective(points, cells) for every row of initial.

    A search stops when it reaches max_evaluations, when the population range falls
    below peps, or when the best value improves by less than pcent percent over kstop
    shuffles. Returns best points, best values, evaluation counts and a trace.
    """
    initial = np.asarray(initial, dtype=float)
    cells, dimensions = initial.shape
    members = 2 * dimensions + 1
    population = complexes * members
    rng = np.random.default_rng(seed)
    x = rng.random((cells, population, dimensions))
    x[:, 0] = initial
    ids = np.arange(cells)
    f = np.stack([objective(x[:, j], ids) for j in range(population)], axis=1)
    calls = np.full(cells, population, dtype=int)
    active = np.ones(cells, dtype=bool)
    history, trace = [], []
    # Linear rank weights used to choose the parents of a simplex.
    weights = (members - np.arange(1, members)).astype(float)

    def sort_population(points, values):
        order = np.argsort(values, axis=1, kind="stable")
        points = np.take_along_axis(points, order[:, :, None], axis=1)
        return points, np.take_along_axis(values, order, axis=1)

    while np.any(active):
        x, f = sort_population(x, f)
        for number in range(complexes):
            positions = np.arange(members) * complexes + number
            points, values = x[:, positions].copy(), f[:, positions].copy()
            for _ in range(members):
                live = active & (calls < max_evaluations)
                if not np.any(live):
                    break
                # Exponential races give rank-weighted sampling without replacement.
                race = -np.log(np.maximum(rng.random((cells, members - 1)), 1e-30)) / weights
                parents = np.argpartition(race, dimensions - 1, axis=1)[:, :dimensions] + 1
                parents = np.sort(np.c_[np.zeros(cells, dtype=int), parents], axis=1)
                simplex = points[ids[:, None], parents]
                worst, worst_value = simplex[:, -1], values[ids, parents[:, -1]]
                centroid = simplex[:, :-1].mean(axis=1)

                # Reflection, or a random point when the reflection leaves the domain.
                trial = 2 * centroid - worst
                outside = ((trial < 0) | (trial > 1)).any(axis=1)
                trial[outside] = rng.random((outside.sum(), dimensions))
                trial_value = worst_value.copy()
                use = np.flatnonzero(live)
                trial_value[use] = objective(trial[use], use)
                calls[use] += 1

                # Contraction toward the centroid.
                failed = live & (trial_value > worst_value) & (calls < max_evaluations)
                use = np.flatnonzero(failed)
                if len(use):
                    trial[use] = worst[use] + 0.5 * (centroid[use] - worst[use])
                    trial_value[use] = objective(trial[use], use)
                    calls[use] += 1

                # Random replacement.
                failed = failed & (trial_value > worst_value) & (calls < max_evaluations)
                use = np.flatnonzero(failed)
                if len(use):
                    trial[use] = rng.random((len(use), dimensions))
                    trial_value[use] = objective(trial[use], use)
                    calls[use] += 1

                use = np.flatnonzero(live)
                points[use, parents[use, -1]] = trial[use]
                values[use, parents[use, -1]] = trial_value[use]
                points, values = sort_population(points, values)
            x[:, positions], f[:, positions] = points, values

        x, f = sort_population(x, f)
        best = f[:, 0].copy()
        history.append(best)
        ranges = np.ptp(x, axis=1)
        geometric_range = np.exp(np.mean(np.log(np.maximum(ranges, 1e-30)), axis=1))
        improvement = np.full(cells, np.inf)
        if len(history) > kstop:
            past = np.asarray(history[-(kstop + 1) :])
            scale = np.maximum(np.mean(np.abs(past), axis=0), 1e-30)
            improvement = 100 * np.abs(past[-1] - past[0]) / scale
        trace.append(
            {
                "shuffle": len(history),
                "active_cells": int(active.sum()),
                "median_evaluations": float(np.median(calls)),
                "median_best_objective": float(np.median(best)),
                "maximum_best_objective": float(np.max(best)),
            }
        )
        active = (
            active & (calls < max_evaluations) & (geometric_range > peps) & (improvement > pcent)
        )
    if np.any(calls > max_evaluations) or not np.isfinite(f).all():
        raise RuntimeError("SCE-UA exceeded its budget or returned non-finite values")
    return x[:, 0], f[:, 0], calls, trace


def self_test():
    """Check convergence on quadratics and improvement on a multimodal function."""
    rng = np.random.default_rng(73)
    centers = rng.uniform(0.1, 0.9, (12, 5))
    _, value, _, _ = search(
        lambda x, ids: np.sum((x - centers[ids]) ** 2, axis=1), rng.random((12, 5)), seed=19
    )
    assert value.max() < 1e-5

    def rastrigin(x, ids):
        z = (x - 0.5) * 10.24
        return 20 + np.sum(z * z - 10 * np.cos(2 * np.pi * z), axis=1)

    start = rng.random((6, 2))
    before = rastrigin(start, None)
    x, value, calls, _ = search(rastrigin, start, seed=21)
    assert np.all((x >= 0) & (x <= 1)) and np.all(calls <= 10000)
    assert np.all(value <= before) and np.median(value) < 0.1 * np.median(before)


if __name__ == "__main__":
    self_test()
    print("SCE-UA self-test passed")
