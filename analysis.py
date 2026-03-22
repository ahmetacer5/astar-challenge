"""
Simulation Analysis Utilities

Tools for analyzing viewport observations and building predictions.
"""

import numpy as np
from typing import Optional
from dataclasses import dataclass, field
from collections import defaultdict


@dataclass
class ViewportObservation:
    """Single simulation observation through a viewport."""
    seed_index: int
    viewport_x: int
    viewport_y: int
    viewport_w: int
    viewport_h: int
    grid: list[list[int]]  # Terrain codes in viewport
    settlements: list[dict]  # Settlements with full stats
    full_width: int
    full_height: int


@dataclass
class CellStats:
    """Statistics for a single cell across multiple observations."""
    observations: list[int] = field(default_factory=list)  # Terrain codes observed

    def add_observation(self, terrain_code: int):
        self.observations.append(terrain_code)

    @property
    def count(self) -> int:
        return len(self.observations)

    def get_class_distribution(self) -> np.ndarray:
        """
        Compute probability distribution over 6 classes.
        Maps terrain codes to class indices:
            0,10,11 -> 0 (Empty/Ocean/Plains)
            1-5 -> 1-5 (Settlement, Port, Ruin, Forest, Mountain)
        """
        dist = np.zeros(6)
        if not self.observations:
            return dist

        for code in self.observations:
            if code in (0, 10, 11):
                class_idx = 0
            else:
                class_idx = code
            dist[class_idx] += 1

        return dist / dist.sum()


class SeedAnalyzer:
    """Analyzes observations for a single seed."""

    def __init__(self, seed_index: int, map_width: int, map_height: int):
        self.seed_index = seed_index
        self.map_width = map_width
        self.map_height = map_height

        # Cell stats: cell_stats[y][x] = CellStats
        self.cell_stats: dict[tuple[int, int], CellStats] = defaultdict(CellStats)

        # All observations
        self.observations: list[ViewportObservation] = []

        # Initial state (from round details)
        self.initial_grid: Optional[list[list[int]]] = None
        self.initial_settlements: Optional[list[dict]] = None

    def set_initial_state(self, grid: list[list[int]], settlements: list[dict]):
        """Set the known initial state for this seed."""
        self.initial_grid = grid
        self.initial_settlements = settlements

    def add_observation(self, obs: ViewportObservation):
        """Add a viewport observation."""
        self.observations.append(obs)

        # Update cell stats for each cell in the viewport
        for dy, row in enumerate(obs.grid):
            for dx, terrain_code in enumerate(row):
                x = obs.viewport_x + dx
                y = obs.viewport_y + dy
                if 0 <= x < self.map_width and 0 <= y < self.map_height:
                    self.cell_stats[(y, x)].add_observation(terrain_code)

    def get_observation_coverage(self) -> np.ndarray:
        """Get observation count per cell as 2D array."""
        coverage = np.zeros((self.map_height, self.map_width), dtype=int)
        for (y, x), stats in self.cell_stats.items():
            coverage[y, x] = stats.count
        return coverage

    def build_prediction(self, min_prob: float = 0.01) -> np.ndarray:
        """
        Build H×W×6 prediction tensor from observations.

        For cells with observations: use empirical distribution
        For cells without observations: use uniform distribution
        Applies minimum probability floor and renormalizes.

        Args:
            min_prob: Minimum probability floor per class (default 0.01)

        Returns:
            np.ndarray of shape (height, width, 6)
        """
        prediction = np.full((self.map_height, self.map_width, 6), 1/6)

        for (y, x), stats in self.cell_stats.items():
            if stats.count > 0:
                prediction[y, x] = stats.get_class_distribution()

        # Apply minimum probability floor
        prediction = np.maximum(prediction, min_prob)
        prediction = prediction / prediction.sum(axis=-1, keepdims=True)

        return prediction

    def get_settlement_stats(self) -> dict:
        """Aggregate settlement statistics from observations."""
        all_settlements = []
        for obs in self.observations:
            all_settlements.extend(obs.settlements)

        if not all_settlements:
            return {"count": 0}

        # Group by position
        by_pos = defaultdict(list)
        for s in all_settlements:
            by_pos[(s["x"], s["y"])].append(s)

        return {
            "unique_positions": len(by_pos),
            "total_observations": len(all_settlements),
            "positions": {
                pos: {
                    "observation_count": len(slist),
                    "avg_population": np.mean([s.get("population", 0) for s in slist]),
                    "avg_food": np.mean([s.get("food", 0) for s in slist]),
                    "avg_wealth": np.mean([s.get("wealth", 0) for s in slist]),
                    "avg_defense": np.mean([s.get("defense", 0) for s in slist]),
                    "alive_rate": np.mean([s.get("alive", False) for s in slist]),
                    "port_rate": np.mean([s.get("has_port", False) for s in slist]),
                }
                for pos, slist in by_pos.items()
            }
        }


class RoundAnalyzer:
    """Analyzes observations across all seeds in a round."""

    def __init__(self, round_id: str, map_width: int, map_height: int, seeds_count: int = 5):
        self.round_id = round_id
        self.map_width = map_width
        self.map_height = map_height
        self.seeds_count = seeds_count

        # Per-seed analyzers
        self.seeds: dict[int, SeedAnalyzer] = {
            i: SeedAnalyzer(i, map_width, map_height)
            for i in range(seeds_count)
        }

    def set_initial_states(self, initial_states: list[dict]):
        """Set initial states from round details."""
        for i, state in enumerate(initial_states):
            if i < self.seeds_count:
                self.seeds[i].set_initial_state(
                    state.get("grid", []),
                    state.get("settlements", [])
                )

    def add_simulation_result(self, seed_index: int, result: dict):
        """Add a simulation result from the API."""
        viewport = result.get("viewport", {})
        obs = ViewportObservation(
            seed_index=seed_index,
            viewport_x=viewport.get("x", 0),
            viewport_y=viewport.get("y", 0),
            viewport_w=viewport.get("w", 15),
            viewport_h=viewport.get("h", 15),
            grid=result.get("grid", []),
            settlements=result.get("settlements", []),
            full_width=result.get("width", self.map_width),
            full_height=result.get("height", self.map_height)
        )
        self.seeds[seed_index].add_observation(obs)

    def get_total_observations(self) -> int:
        """Total observations across all seeds."""
        return sum(len(s.observations) for s in self.seeds.values())

    def build_all_predictions(self, min_prob: float = 0.01) -> dict[int, np.ndarray]:
        """Build predictions for all seeds."""
        return {
            i: analyzer.build_prediction(min_prob)
            for i, analyzer in self.seeds.items()
        }

    def get_coverage_summary(self) -> dict:
        """Summary of observation coverage per seed."""
        return {
            i: {
                "observations": len(analyzer.observations),
                "cells_observed": len(analyzer.cell_stats),
                "total_cells": self.map_width * self.map_height,
                "coverage_pct": len(analyzer.cell_stats) / (self.map_width * self.map_height) * 100
            }
            for i, analyzer in self.seeds.items()
        }


def compute_entropy(probs: np.ndarray) -> float:
    """Compute entropy of a probability distribution."""
    probs = np.clip(probs, 1e-10, 1.0)
    return -np.sum(probs * np.log(probs))


def compute_kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """
    Compute KL divergence D(p||q).
    p = ground truth, q = prediction
    """
    p = np.clip(p, 1e-10, 1.0)
    q = np.clip(q, 1e-10, 1.0)
    return np.sum(p * np.log(p / q))


def estimate_score(prediction: np.ndarray, ground_truth: np.ndarray) -> float:
    """
    Estimate score using entropy-weighted KL divergence.

    score = max(0, min(100, 100 × exp(-3 × weighted_kl)))
    """
    h, w, c = prediction.shape
    assert ground_truth.shape == (h, w, c)

    total_weighted_kl = 0.0
    total_entropy = 0.0

    for y in range(h):
        for x in range(w):
            p = ground_truth[y, x]
            q = prediction[y, x]

            entropy = compute_entropy(p)
            if entropy > 1e-6:  # Only count dynamic cells
                kl = compute_kl_divergence(p, q)
                total_weighted_kl += entropy * kl
                total_entropy += entropy

    if total_entropy < 1e-6:
        return 100.0  # All static cells

    weighted_kl = total_weighted_kl / total_entropy
    score = 100 * np.exp(-3 * weighted_kl)
    return max(0.0, min(100.0, score))


def create_uniform_prediction(height: int, width: int, min_prob: float = 0.01) -> np.ndarray:
    """Create a uniform baseline prediction."""
    pred = np.full((height, width, 6), 1/6)
    pred = np.maximum(pred, min_prob)
    pred = pred / pred.sum(axis=-1, keepdims=True)
    return pred


def apply_initial_state(prediction: np.ndarray, initial_grid: list[list[int]],
                        static_confidence: float = 0.9) -> np.ndarray:
    """
    Adjust prediction based on initial state.

    Mountains stay mountains. Ocean stays ocean.
    For dynamic cells, blend initial state with uniform.
    """
    h, w, _ = prediction.shape

    for y, row in enumerate(initial_grid):
        for x, code in enumerate(row):
            if y >= h or x >= w:
                continue

            # Convert to class index
            if code in (0, 10, 11):
                class_idx = 0
            else:
                class_idx = code

            # Mountains and ocean are static
            if code == 5:  # Mountain
                prediction[y, x] = [0.01, 0.01, 0.01, 0.01, 0.01, 0.95]
            elif code == 10:  # Ocean
                prediction[y, x] = [0.95, 0.01, 0.01, 0.01, 0.01, 0.01]
            elif code == 4:  # Forest - mostly static
                prediction[y, x] = [0.05, 0.02, 0.01, 0.02, 0.88, 0.02]

    # Renormalize
    prediction = prediction / prediction.sum(axis=-1, keepdims=True)
    return prediction
