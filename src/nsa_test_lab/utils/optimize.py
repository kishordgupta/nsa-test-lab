"""Objectives shared by the optimisation-based detector generators."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

__all__ = ["anneal", "compete", "coverage_credit"]


def _covers(probes, centers, radii):
    return cdist(probes, centers) <= np.maximum(radii, 0)


def coverage_credit(space, probes, centers, radii):
    """Share of probes credited to each detector, splitting shared probes.

    A tiny clearance term orders detectors that cover no probe, which is
    common in high dimensions.
    """
    hits = _covers(probes, centers, radii)
    shared = hits / np.maximum(hits.sum(axis=1, keepdims=True), 1)
    return shared.sum(axis=0) / max(len(probes), 1) + 1e-3 * np.tanh(radii)


def compete(space, probes, parents, children):
    """Fitness of each parent and of the child that would replace it.

    Both values use the population with parent ``j`` removed, so a child wins
    only by covering non-self space the other detectors leave open.
    Non-tolerant positions have negative fitness. Returns
    ``(parent_fitness, child_fitness)``.
    """
    r_parent, r_child = space.clearance(parents), space.clearance(children)
    p_hits = _covers(probes, parents, r_parent) & (r_parent > 0)
    c_hits = _covers(probes, children, r_child) & (r_child > 0)
    others = p_hits.sum(axis=1, keepdims=True) - p_hits
    weight = 1.0 / (1.0 + others)

    def fitness(hits, radii):
        value = (hits * weight).sum(axis=0) / max(len(probes), 1)
        value = value + 1e-3 * np.tanh(radii)
        return np.where(radii > 0, value, np.minimum(radii, 0) - 1.0)

    return fitness(p_hits, r_parent), fitness(c_hits, r_child)


def anneal(space, rng, centers, radius, sweeps, reheats=0, cooling=0.9):
    """Spread equal-radius detectors apart by simulated annealing.

    The energy is the Gaussian overlap ``sum exp(-d^2 / radius^2)`` between
    detector pairs (Gonzalez et al., 2003). Moves that would touch a self
    ball are rejected, so tolerance holds throughout. ``reheats`` restarts
    the temperature schedule from the best state. Returns
    ``(best_centers, initial_energy, best_energy)``.
    """
    centers = centers.copy()

    def affinity(point, others):
        gap = np.sum((others - point) ** 2, axis=1)
        return float(np.exp(-gap / radius ** 2).sum())

    pairwise = np.exp(-cdist(centers, centers, "sqeuclidean") / radius ** 2)
    energy = initial = float(np.triu(pairwise, 1).sum())
    best, best_centers = energy, centers.copy()
    for cycle in range(reheats + 1):
        temperature = 1.0 / (cycle + 1)
        step = 2.0 * radius
        centers, energy = best_centers.copy(), best
        for _ in range(sweeps):
            moves = centers + rng.normal(
                scale=step / np.sqrt(space.n_features), size=centers.shape)
            moves = space.clip(moves)
            tolerant = space.clearance(moves) >= radius
            for j in np.flatnonzero(tolerant):
                others = np.delete(centers, j, axis=0)
                delta = affinity(moves[j], others) - affinity(
                    centers[j], others)
                if delta <= 0 or rng.uniform() < np.exp(-delta / temperature):
                    centers[j] = moves[j]
                    energy += delta
                    if energy < best:
                        best, best_centers = energy, centers.copy()
            temperature *= cooling
            step *= cooling
    return best_centers, initial, best
