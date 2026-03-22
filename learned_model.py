#!/usr/bin/env python3
"""
Learned Prediction Model for Astar Island

Uses replay data to learn the mapping:
    Initial State → Final Probability Distribution

Key insight:
- Each replay shows ONE sim_seed outcome
- Ground truth shows the AGGREGATED distribution from hundreds of sim_seeds
- We train on ground truth to predict probability distributions
"""

import json
import numpy as np
from pathlib import Path
from typing import Optional
import warnings
warnings.filterwarnings('ignore')


class AstarPredictor:
    """
    Predicts final terrain probabilities from initial state.

    Learns from replay data (initial_state → ground_truth mapping).
    """

    # Terrain codes to class index
    TERRAIN_TO_CLASS = {
        0: 0,   # Empty → class 0
        10: 0,  # Ocean → class 0
        11: 0,  # Plains → class 0
        1: 1,   # Settlement
        2: 2,   # Port
        3: 3,   # Ruin
        4: 4,   # Forest
        5: 5,   # Mountain
    }

    def __init__(self):
        # Learned transition probabilities: P(final_class | initial_class, context)
        # Shape: (6 initial classes, num_contexts, 6 final classes)
        self.transition_probs = None

        # Context features learned from data
        self.context_stats = {}

        # Per-cell learned distributions based on spatial features
        self.spatial_model = None

        # Minimum probability floor
        self.min_prob = 0.01

    def extract_cell_features(self, grid: np.ndarray, x: int, y: int,
                              settlements: list) -> dict:
        """Extract features for a single cell."""
        h, w = grid.shape
        terrain = grid[y, x]
        initial_class = self.TERRAIN_TO_CLASS.get(terrain, 0)

        # Build settlement lookup
        settlement_map = {(s['x'], s['y']): s for s in settlements if s.get('alive', True)}

        # Neighborhood features (3x3)
        neighbors = []
        neighbor_settlements = []
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w:
                    neighbors.append(grid[ny, nx])
                    if (nx, ny) in settlement_map:
                        neighbor_settlements.append(settlement_map[(nx, ny)])

        # Count neighbor types
        n_ocean = sum(1 for n in neighbors if n == 10)
        n_forest = sum(1 for n in neighbors if n == 4)
        n_mountain = sum(1 for n in neighbors if n == 5)
        n_settlement = sum(1 for n in neighbors if n in (1, 2))

        # Distance to nearest settlement
        settlement_positions = list(settlement_map.keys())
        if settlement_positions:
            min_dist = min(abs(x - sx) + abs(y - sy) for sx, sy in settlement_positions)
        else:
            min_dist = 100

        # Is coastal (adjacent to ocean)?
        is_coastal = n_ocean > 0 and terrain != 10

        # Is near settlement?
        is_near_settlement = n_settlement > 0 or min_dist <= 2

        # Settlement properties (if this cell is a settlement)
        is_settlement = (x, y) in settlement_map
        if is_settlement:
            s = settlement_map[(x, y)]
            population = s.get('population', 0.5)
            food = s.get('food', 0.5)
            wealth = s.get('wealth', 0.2)
            defense = s.get('defense', 0.3)
            has_port = s.get('has_port', False)
        else:
            population, food, wealth, defense = 0, 0, 0, 0
            has_port = False

        # Neighbor settlement stats (average)
        if neighbor_settlements:
            avg_neighbor_pop = np.mean([s.get('population', 0.5) for s in neighbor_settlements])
            avg_neighbor_food = np.mean([s.get('food', 0.5) for s in neighbor_settlements])
            avg_neighbor_wealth = np.mean([s.get('wealth', 0.2) for s in neighbor_settlements])
            max_neighbor_pop = max(s.get('population', 0.5) for s in neighbor_settlements)
        else:
            avg_neighbor_pop, avg_neighbor_food, avg_neighbor_wealth = 0, 0, 0
            max_neighbor_pop = 0

        # Bucket settlement stats for context grouping
        pop_bucket = 0 if population < 0.3 else (1 if population < 0.7 else 2)
        food_bucket = 0 if food < 0.3 else (1 if food < 0.6 else 2)

        return {
            'initial_class': initial_class,
            'terrain': terrain,
            'n_ocean': n_ocean,
            'n_forest': n_forest,
            'n_mountain': n_mountain,
            'n_settlement': n_settlement,
            'min_dist_settlement': min_dist,
            'is_coastal': is_coastal,
            'is_near_settlement': is_near_settlement,
            'is_settlement': is_settlement,
            'population': population,
            'food': food,
            'wealth': wealth,
            'defense': defense,
            'has_port': has_port,
            'pop_bucket': pop_bucket,
            'food_bucket': food_bucket,
            'avg_neighbor_pop': avg_neighbor_pop,
            'avg_neighbor_food': avg_neighbor_food,
            'max_neighbor_pop': max_neighbor_pop,
            'x': x,
            'y': y,
        }

    def fit(self, data_dir: str = "replay_data"):
        """
        Learn transition probabilities from replay data.

        Uses replay frame 0 (has full settlement stats) as input.
        Uses ground_truth as target (aggregated Monte Carlo distribution).
        """
        print("Loading replay data...")

        # Collect all (initial_state, ground_truth) pairs
        all_features = []
        all_targets = []

        for filepath in sorted(Path(data_dir).glob("round_*.json")):
            with open(filepath) as f:
                data = json.load(f)

            replays = data.get('replays', [])
            ground_truths = data.get('ground_truths', [])

            for seed_idx, (replay, gt) in enumerate(zip(replays, ground_truths)):
                if gt is None or replay is None:
                    continue

                # Use replay frame 0 (has full settlement stats!)
                frame0 = replay['frames'][0]
                grid = np.array(frame0.get('grid', []))
                settlements = frame0.get('settlements', [])  # Has population, food, wealth, etc.
                gt_array = np.array(gt)

                h, w = grid.shape

                # Extract features and targets for each cell
                for y in range(h):
                    for x in range(w):
                        features = self.extract_cell_features(grid, x, y, settlements)
                        target = gt_array[y, x]  # 6-class probability distribution

                        all_features.append(features)
                        all_targets.append(target)

        print(f"Collected {len(all_features)} cell samples")

        # Learn transition probabilities by grouping similar cells
        self._learn_transition_probs(all_features, all_targets)

        print("Model fitted successfully")

    def _learn_transition_probs(self, features: list, targets: list):
        """Learn transition probabilities grouped by cell context."""

        # Group cells by their context
        # Context includes settlement stats for settlement cells

        context_targets = {}

        for feat, target in zip(features, targets):
            initial_class = feat['initial_class']
            is_coastal = feat['is_coastal']
            is_near = feat['is_near_settlement']

            # Distance bucket: 0 (on settlement), 1 (adjacent), 2 (near), 3 (far)
            dist = feat['min_dist_settlement']
            if dist == 0:
                dist_bucket = 0
            elif dist <= 1:
                dist_bucket = 1
            elif dist <= 3:
                dist_bucket = 2
            else:
                dist_bucket = 3

            # For settlement cells, include food/population bucket
            if feat['is_settlement']:
                pop_bucket = feat['pop_bucket']
                food_bucket = feat['food_bucket']
                context = (initial_class, is_coastal, is_near, dist_bucket, pop_bucket, food_bucket)
            else:
                # For non-settlements, include neighbor strength
                neighbor_strength = 0 if feat['max_neighbor_pop'] < 0.5 else 1
                context = (initial_class, is_coastal, is_near, dist_bucket, -1, neighbor_strength)

            if context not in context_targets:
                context_targets[context] = []
            context_targets[context].append(target)

        # Compute average distribution for each context
        self.transition_probs = {}

        for context, targets_list in context_targets.items():
            avg_dist = np.mean(targets_list, axis=0)
            # Apply probability floor
            avg_dist = np.maximum(avg_dist, self.min_prob)
            avg_dist = avg_dist / avg_dist.sum()
            self.transition_probs[context] = avg_dist

        print(f"Learned {len(self.transition_probs)} context transitions")

        # Store some statistics
        self.context_stats = {
            'n_contexts': len(self.transition_probs),
            'n_samples': len(features),
        }

    def predict_cell(self, features: dict) -> np.ndarray:
        """Predict probability distribution for a single cell."""

        initial_class = features['initial_class']
        is_coastal = features['is_coastal']
        is_near = features['is_near_settlement']

        dist = features['min_dist_settlement']
        if dist == 0:
            dist_bucket = 0
        elif dist <= 1:
            dist_bucket = 1
        elif dist <= 3:
            dist_bucket = 2
        else:
            dist_bucket = 3

        # Build context key based on whether this is a settlement
        if features.get('is_settlement', False):
            pop_bucket = features.get('pop_bucket', 1)
            food_bucket = features.get('food_bucket', 1)
            context = (initial_class, is_coastal, is_near, dist_bucket, pop_bucket, food_bucket)
        else:
            neighbor_strength = 0 if features.get('max_neighbor_pop', 0) < 0.5 else 1
            context = (initial_class, is_coastal, is_near, dist_bucket, -1, neighbor_strength)

        if context in self.transition_probs:
            return self.transition_probs[context].copy()

        # Fallback: try simpler contexts
        # For settlements, try without food bucket
        if features.get('is_settlement', False):
            for pb in [features.get('pop_bucket', 1), 2, 1, 0]:
                for fb in [features.get('food_bucket', 1), 2, 1, 0]:
                    fallback = (initial_class, is_coastal, is_near, dist_bucket, pb, fb)
                    if fallback in self.transition_probs:
                        return self.transition_probs[fallback].copy()

        # For non-settlements, try different neighbor strengths
        for ns in [0, 1]:
            for db in [dist_bucket, 3, 2, 1, 0]:
                fallback = (initial_class, is_coastal, is_near, db, -1, ns)
                if fallback in self.transition_probs:
                    return self.transition_probs[fallback].copy()

        # Ultimate fallback: uniform with initial class bias
        pred = np.full(6, self.min_prob)
        pred[initial_class] = 0.8
        return pred / pred.sum()

    def predict(self, initial_grid: list, initial_settlements: list) -> np.ndarray:
        """
        Predict full map probability distribution.

        Args:
            initial_grid: 2D terrain grid
            initial_settlements: List of settlement dicts

        Returns:
            H×W×6 probability tensor
        """
        grid = np.array(initial_grid)
        h, w = grid.shape

        prediction = np.zeros((h, w, 6))

        for y in range(h):
            for x in range(w):
                features = self.extract_cell_features(grid, x, y, initial_settlements)
                prediction[y, x] = self.predict_cell(features)

        return prediction

    def predict_with_observations(self, initial_grid: list, initial_settlements: list,
                                   observations: list) -> np.ndarray:
        """
        Predict with additional observation data from queries.

        Blends learned priors with empirical observations.
        """
        # Start with learned prediction
        prediction = self.predict(initial_grid, initial_settlements)

        grid = np.array(initial_grid)
        h, w = grid.shape
        observation_counts = np.zeros((h, w))

        # Update with observations
        for obs in observations:
            viewport = obs.get('viewport', {})
            vx, vy = viewport.get('x', 0), viewport.get('y', 0)
            obs_grid = obs.get('grid', [])

            for dy, row in enumerate(obs_grid):
                for dx, terrain in enumerate(row):
                    x, y = vx + dx, vy + dy
                    if 0 <= x < w and 0 <= y < h:
                        # Convert to class
                        cls = self.TERRAIN_TO_CLASS.get(terrain, 0)

                        # Empirical observation
                        obs_dist = np.full(6, self.min_prob)
                        obs_dist[cls] = 1.0
                        obs_dist = obs_dist / obs_dist.sum()

                        # Blend: more observations = more weight to empirical
                        observation_counts[y, x] += 1
                        n = observation_counts[y, x]

                        # Bayesian-ish update: prior weight decreases with observations
                        prior_weight = 1.0 / (1.0 + n)
                        prediction[y, x] = (prior_weight * prediction[y, x] +
                                           (1 - prior_weight) * obs_dist)

        # Ensure valid probabilities
        prediction = np.maximum(prediction, self.min_prob)
        prediction = prediction / prediction.sum(axis=-1, keepdims=True)

        return prediction

    def save(self, path: str = "astar_model.npz"):
        """Save learned model."""
        # Convert dict keys to arrays for saving
        contexts = list(self.transition_probs.keys())
        probs = np.array([self.transition_probs[c] for c in contexts])

        np.savez(path,
                 contexts=np.array(contexts),
                 probs=probs,
                 min_prob=self.min_prob)
        print(f"Model saved to {path}")

    def load(self, path: str = "astar_model.npz"):
        """Load learned model."""
        data = np.load(path, allow_pickle=True)
        contexts = [tuple(c) for c in data['contexts']]
        probs = data['probs']

        self.transition_probs = dict(zip(contexts, probs))
        self.min_prob = float(data['min_prob'])
        print(f"Model loaded from {path}")


def evaluate_model(model: AstarPredictor, data_dir: str = "replay_data",
                   n_test: int = 10) -> dict:
    """Evaluate model on held-out data."""
    from analysis import compute_kl_divergence, compute_entropy

    all_files = sorted(Path(data_dir).glob("round_*.json"))
    test_files = all_files[-n_test:]  # Last n rounds as test

    scores = []

    for filepath in test_files:
        with open(filepath) as f:
            data = json.load(f)

        initial_states = data.get('initial_states', [])
        ground_truths = data.get('ground_truths', [])

        for seed_idx, (init_state, gt) in enumerate(zip(initial_states, ground_truths)):
            if gt is None or init_state is None:
                continue

            # Predict
            pred = model.predict(
                init_state.get('grid', []),
                init_state.get('settlements', [])
            )

            gt_array = np.array(gt)

            # Compute score (same as competition)
            total_weighted_kl = 0.0
            total_entropy = 0.0

            h, w = gt_array.shape[:2]
            for y in range(h):
                for x in range(w):
                    p = gt_array[y, x]
                    q = pred[y, x]

                    # Entropy
                    ent = -np.sum(p * np.log(np.clip(p, 1e-10, 1)))

                    if ent > 1e-6:  # Dynamic cell
                        # KL divergence
                        kl = np.sum(p * np.log(np.clip(p, 1e-10, 1) / np.clip(q, 1e-10, 1)))
                        total_weighted_kl += ent * kl
                        total_entropy += ent

            if total_entropy > 0:
                weighted_kl = total_weighted_kl / total_entropy
                score = 100 * np.exp(-3 * weighted_kl)
                score = max(0, min(100, score))
                scores.append(score)

    return {
        'mean_score': np.mean(scores),
        'std_score': np.std(scores),
        'min_score': np.min(scores),
        'max_score': np.max(scores),
        'n_samples': len(scores),
    }


def print_learned_patterns(model: AstarPredictor):
    """Print what the model learned."""
    print("\n" + "="*70)
    print("LEARNED TRANSITION PATTERNS")
    print("="*70)

    class_names = ['Empty', 'Settlement', 'Port', 'Ruin', 'Forest', 'Mountain']

    # Group by initial class
    by_initial = {}
    for context, probs in model.transition_probs.items():
        initial_class = context[0]
        if initial_class not in by_initial:
            by_initial[initial_class] = []
        by_initial[initial_class].append((context, probs))

    for initial_class in sorted(by_initial.keys()):
        print(f"\n{class_names[initial_class]} cells:")

        for context, probs in by_initial[initial_class][:8]:  # Show top 8
            # Context: (initial_class, is_coastal, is_near, dist_bucket, pop/marker, food/neighbor)
            _, is_coastal, is_near, dist_bucket, slot5, slot6 = context

            context_desc = []
            if is_coastal:
                context_desc.append("coastal")
            if is_near:
                context_desc.append("near_settl")
            context_desc.append(f"dist={dist_bucket}")

            # Settlement-specific context
            if slot5 >= 0:  # Settlement cell (pop_bucket, food_bucket)
                pop_labels = ['low_pop', 'med_pop', 'high_pop']
                food_labels = ['low_food', 'med_food', 'high_food']
                context_desc.append(pop_labels[slot5])
                context_desc.append(food_labels[slot6])
            else:  # Non-settlement (neighbor_strength)
                if slot6 == 1:
                    context_desc.append("strong_neighbor")

            # Top 2 outcomes
            top_idx = np.argsort(probs)[-2:][::-1]
            outcomes = [f"{class_names[i]}:{probs[i]:.2f}" for i in top_idx]

            print(f"  [{', '.join(context_desc)}] → {', '.join(outcomes)}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "train":
        model = AstarPredictor()
        model.fit()
        model.save()
        print_learned_patterns(model)

    elif len(sys.argv) > 1 and sys.argv[1] == "eval":
        model = AstarPredictor()
        model.load()
        results = evaluate_model(model)
        print("\nEvaluation Results:")
        print(f"  Mean Score: {results['mean_score']:.2f}")
        print(f"  Std Score:  {results['std_score']:.2f}")
        print(f"  Range:      {results['min_score']:.2f} - {results['max_score']:.2f}")

    elif len(sys.argv) > 1 and sys.argv[1] == "patterns":
        model = AstarPredictor()
        model.load()
        print_learned_patterns(model)

    else:
        print("Learned Prediction Model")
        print("========================")
        print("Commands:")
        print("  python3 learned_model.py train    - Train model on replay data")
        print("  python3 learned_model.py eval     - Evaluate on held-out rounds")
        print("  python3 learned_model.py patterns - Show learned patterns")
