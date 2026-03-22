#!/usr/bin/env python3
"""
Round-Adaptive Prediction Model for Astar Island

Key insight: Each round has different hidden parameters causing different dynamics.
- Chaotic rounds: High expansion + high collapse = harder to predict
- Stable rounds: Low activity = easier to predict

Strategy:
1. Detect round dynamics from initial state + few observations
2. Adjust prediction confidence based on detected dynamics
3. Use different transition probs for different round types
"""

import json
import numpy as np
from pathlib import Path
from typing import Optional
from dataclasses import dataclass
from enum import Enum


class RoundType(Enum):
    STABLE = "stable"       # Low activity, easy to predict
    MODERATE = "moderate"   # Medium activity
    CHAOTIC = "chaotic"     # High activity, hard to predict


@dataclass
class RoundDynamics:
    """Inferred round-level dynamics."""
    round_type: RoundType
    expansion_intensity: float  # 0-1
    collapse_intensity: float   # 0-1
    confidence_multiplier: float  # How confident should predictions be?

    @classmethod
    def from_observations(cls, observations: list, initial_settlements: int) -> 'RoundDynamics':
        """Infer dynamics from simulation observations."""
        if not observations:
            return cls(RoundType.MODERATE, 0.5, 0.5, 0.8)

        # Analyze observed settlements
        all_settlements = []
        for obs in observations:
            all_settlements.extend(obs.get('settlements', []))

        if not all_settlements:
            return cls(RoundType.MODERATE, 0.5, 0.5, 0.8)

        # Count unique positions and their variance
        positions = [(s['x'], s['y']) for s in all_settlements]
        unique_positions = len(set(positions))

        # Check settlement stats variance
        alive_count = sum(1 for s in all_settlements if s.get('alive', True))
        survival_rate = alive_count / len(all_settlements) if all_settlements else 0.5

        # Estimate dynamics
        if survival_rate > 0.9:
            return cls(RoundType.STABLE, 0.2, 0.1, 1.0)
        elif survival_rate < 0.5:
            return cls(RoundType.CHAOTIC, 0.8, 0.8, 0.5)
        else:
            return cls(RoundType.MODERATE, 0.5, 0.5, 0.7)


class RoundAdaptivePredictor:
    """
    Prediction model that adapts to round-specific dynamics.

    Learns separate transition probabilities for different round types.
    """

    TERRAIN_TO_CLASS = {
        0: 0, 10: 0, 11: 0,  # Empty/Ocean/Plains
        1: 1, 2: 2, 3: 3, 4: 4, 5: 5
    }

    def __init__(self):
        # Separate models for different round types
        self.transition_probs = {
            RoundType.STABLE: {},
            RoundType.MODERATE: {},
            RoundType.CHAOTIC: {},
        }
        self.min_prob = 0.01
        self.round_type_stats = {}

    def _classify_round(self, replay_data: dict) -> RoundType:
        """Classify a round based on its replay dynamics."""
        replays = replay_data.get('replays', [])
        if not replays:
            return RoundType.MODERATE

        total_expansions = 0
        total_collapses = 0
        total_initial = 0

        for replay in replays:
            if replay is None:
                continue

            frames = replay['frames']
            initial = len([s for s in frames[0]['settlements'] if s['alive']])
            total_initial += initial

            for i in range(1, len(frames)):
                prev = set((s['x'], s['y']) for s in frames[i-1]['settlements'] if s['alive'])
                curr = set((s['x'], s['y']) for s in frames[i]['settlements'] if s['alive'])
                total_collapses += len(prev - curr)
                total_expansions += len(curr - prev)

        if total_initial == 0:
            return RoundType.MODERATE

        # Normalize by initial count and number of years
        activity_rate = (total_expansions + total_collapses) / (total_initial * 50 * len(replays))

        if activity_rate < 0.15:
            return RoundType.STABLE
        elif activity_rate > 0.35:
            return RoundType.CHAOTIC
        else:
            return RoundType.MODERATE

    def extract_features(self, grid: np.ndarray, x: int, y: int,
                        settlements: list) -> dict:
        """Extract cell features."""
        h, w = grid.shape
        terrain = grid[y, x]
        initial_class = self.TERRAIN_TO_CLASS.get(terrain, 0)

        settlement_map = {(s['x'], s['y']): s for s in settlements if s.get('alive', True)}

        # Neighborhood
        n_ocean = n_forest = n_mountain = n_settlement = 0
        neighbor_pops = []

        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w:
                    nt = grid[ny, nx]
                    if nt == 10: n_ocean += 1
                    elif nt == 4: n_forest += 1
                    elif nt == 5: n_mountain += 1
                    elif nt in (1, 2):
                        n_settlement += 1
                        if (nx, ny) in settlement_map:
                            neighbor_pops.append(settlement_map[(nx, ny)].get('population', 0.5))

        # Distance to nearest settlement
        if settlement_map:
            min_dist = min(abs(x - sx) + abs(y - sy) for sx, sy in settlement_map.keys())
        else:
            min_dist = 100

        dist_bucket = 0 if min_dist == 0 else (1 if min_dist <= 1 else (2 if min_dist <= 3 else 3))

        is_coastal = n_ocean > 0 and terrain != 10
        is_near = n_settlement > 0 or min_dist <= 2

        # Settlement-specific features
        is_settlement = (x, y) in settlement_map
        if is_settlement:
            s = settlement_map[(x, y)]
            pop = s.get('population', 0.5)
            food = s.get('food', 0.5)
            pop_bucket = 0 if pop < 0.4 else (1 if pop < 0.8 else 2)
            food_bucket = 0 if food < 0.4 else (1 if food < 0.7 else 2)
        else:
            pop_bucket = food_bucket = -1

        # Neighbor strength
        neighbor_strength = 1 if neighbor_pops and max(neighbor_pops) > 0.5 else 0

        return {
            'initial_class': initial_class,
            'is_coastal': is_coastal,
            'is_near': is_near,
            'dist_bucket': dist_bucket,
            'is_settlement': is_settlement,
            'pop_bucket': pop_bucket,
            'food_bucket': food_bucket,
            'neighbor_strength': neighbor_strength,
        }

    def _make_context(self, feat: dict) -> tuple:
        """Create context key from features."""
        if feat['is_settlement']:
            return (feat['initial_class'], feat['is_coastal'], feat['is_near'],
                    feat['dist_bucket'], feat['pop_bucket'], feat['food_bucket'])
        else:
            return (feat['initial_class'], feat['is_coastal'], feat['is_near'],
                    feat['dist_bucket'], -1, feat['neighbor_strength'])

    def fit(self, data_dir: str = "replay_data"):
        """Train model with round-type awareness."""
        print("Loading and classifying rounds...")

        # First pass: classify rounds
        round_classifications = {}
        for filepath in sorted(Path(data_dir).glob("round_*.json")):
            with open(filepath) as f:
                data = json.load(f)
            round_type = self._classify_round(data)
            round_classifications[filepath] = round_type
            print(f"  Round {data['round_number']}: {round_type.value}")

        # Count rounds per type
        type_counts = {}
        for rt in round_classifications.values():
            type_counts[rt] = type_counts.get(rt, 0) + 1
        print(f"\nRound type distribution: {type_counts}")

        # Second pass: learn transitions per round type
        context_targets = {rt: {} for rt in RoundType}

        for filepath, round_type in round_classifications.items():
            with open(filepath) as f:
                data = json.load(f)

            replays = data.get('replays', [])
            ground_truths = data.get('ground_truths', [])

            for replay, gt in zip(replays, ground_truths):
                if replay is None or gt is None:
                    continue

                frame0 = replay['frames'][0]
                grid = np.array(frame0['grid'])
                settlements = frame0['settlements']
                gt_array = np.array(gt)

                h, w = grid.shape
                for y in range(h):
                    for x in range(w):
                        feat = self.extract_features(grid, x, y, settlements)
                        context = self._make_context(feat)
                        target = gt_array[y, x]

                        if context not in context_targets[round_type]:
                            context_targets[round_type][context] = []
                        context_targets[round_type][context].append(target)

        # Compute average distributions
        for round_type in RoundType:
            for context, targets in context_targets[round_type].items():
                avg = np.mean(targets, axis=0)
                avg = np.maximum(avg, self.min_prob)
                avg = avg / avg.sum()
                self.transition_probs[round_type][context] = avg
            print(f"  {round_type.value}: {len(self.transition_probs[round_type])} contexts")

        self.round_type_stats = type_counts
        print("Model fitted successfully")

    def predict_cell(self, feat: dict, round_type: RoundType = RoundType.MODERATE) -> np.ndarray:
        """Predict with round-type awareness."""
        context = self._make_context(feat)

        # Try exact match first
        if context in self.transition_probs[round_type]:
            return self.transition_probs[round_type][context].copy()

        # Fallback to MODERATE type (most common)
        if context in self.transition_probs[RoundType.MODERATE]:
            return self.transition_probs[RoundType.MODERATE][context].copy()

        # Try any type
        for rt in RoundType:
            if context in self.transition_probs[rt]:
                return self.transition_probs[rt][context].copy()

        # Ultimate fallback
        pred = np.full(6, self.min_prob)
        pred[feat['initial_class']] = 0.8
        return pred / pred.sum()

    def predict(self, initial_grid: list, settlements: list,
                round_type: RoundType = RoundType.MODERATE,
                dynamics: Optional[RoundDynamics] = None) -> np.ndarray:
        """Predict full map with round-type awareness."""
        grid = np.array(initial_grid)
        h, w = grid.shape
        prediction = np.zeros((h, w, 6))

        for y in range(h):
            for x in range(w):
                feat = self.extract_features(grid, x, y, settlements)
                prediction[y, x] = self.predict_cell(feat, round_type)

        # Adjust confidence based on dynamics
        if dynamics and dynamics.round_type == RoundType.CHAOTIC:
            # For chaotic rounds, soften predictions (more uncertainty)
            uniform = np.full(6, 1/6)
            blend = dynamics.confidence_multiplier
            prediction = blend * prediction + (1 - blend) * uniform
            prediction = prediction / prediction.sum(axis=-1, keepdims=True)

        return prediction

    def detect_round_type_from_observations(self, observations: list) -> RoundType:
        """Detect round type from limited observations."""
        if not observations:
            return RoundType.MODERATE

        # Look at settlement survival in observations
        total_settlements = 0
        alive_settlements = 0

        for obs in observations:
            for s in obs.get('settlements', []):
                total_settlements += 1
                if s.get('alive', True):
                    alive_settlements += 1

        if total_settlements == 0:
            return RoundType.MODERATE

        survival_rate = alive_settlements / total_settlements

        if survival_rate > 0.85:
            return RoundType.STABLE
        elif survival_rate < 0.5:
            return RoundType.CHAOTIC
        else:
            return RoundType.MODERATE

    def save(self, path: str = "round_adaptive_model.npz"):
        """Save model."""
        save_data = {
            'min_prob': self.min_prob,
        }
        for rt in RoundType:
            contexts = list(self.transition_probs[rt].keys())
            probs = [self.transition_probs[rt][c] for c in contexts]
            save_data[f'{rt.value}_contexts'] = np.array(contexts, dtype=object)
            save_data[f'{rt.value}_probs'] = np.array(probs)

        np.savez(path, **save_data)
        print(f"Model saved to {path}")

    def load(self, path: str = "round_adaptive_model.npz"):
        """Load model."""
        data = np.load(path, allow_pickle=True)
        self.min_prob = float(data['min_prob'])

        for rt in RoundType:
            contexts = data[f'{rt.value}_contexts']
            probs = data[f'{rt.value}_probs']
            self.transition_probs[rt] = {tuple(c): p for c, p in zip(contexts, probs)}

        print(f"Model loaded from {path}")


def evaluate_round_adaptive(model: RoundAdaptivePredictor, data_dir: str = "replay_data"):
    """Evaluate with round-type awareness."""
    scores_by_type = {rt: [] for rt in RoundType}

    for filepath in sorted(Path(data_dir).glob("round_*.json")):
        with open(filepath) as f:
            data = json.load(f)

        round_type = model._classify_round(data)

        for replay, gt in zip(data.get('replays', []), data.get('ground_truths', [])):
            if replay is None or gt is None:
                continue

            frame0 = replay['frames'][0]
            pred = model.predict(frame0['grid'], frame0['settlements'], round_type)
            gt_array = np.array(gt)

            # Compute score
            total_weighted_kl = 0.0
            total_entropy = 0.0
            h, w = gt_array.shape[:2]

            for y in range(h):
                for x in range(w):
                    p = gt_array[y, x]
                    q = pred[y, x]
                    ent = -np.sum(p * np.log(np.clip(p, 1e-10, 1)))
                    if ent > 1e-6:
                        kl = np.sum(p * np.log(np.clip(p, 1e-10, 1) / np.clip(q, 1e-10, 1)))
                        total_weighted_kl += ent * kl
                        total_entropy += ent

            if total_entropy > 0:
                weighted_kl = total_weighted_kl / total_entropy
                score = max(0, min(100, 100 * np.exp(-3 * weighted_kl)))
                scores_by_type[round_type].append(score)

    print("\n" + "="*60)
    print("EVALUATION BY ROUND TYPE")
    print("="*60)

    all_scores = []
    for rt in RoundType:
        scores = scores_by_type[rt]
        if scores:
            print(f"\n{rt.value.upper()}:")
            print(f"  Mean: {np.mean(scores):.2f}")
            print(f"  Std:  {np.std(scores):.2f}")
            print(f"  N:    {len(scores)}")
            all_scores.extend(scores)

    print(f"\nOVERALL: {np.mean(all_scores):.2f} ± {np.std(all_scores):.2f}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "train":
        model = RoundAdaptivePredictor()
        model.fit()
        model.save()

    elif len(sys.argv) > 1 and sys.argv[1] == "eval":
        model = RoundAdaptivePredictor()
        model.load()
        evaluate_round_adaptive(model)

    else:
        print("Round-Adaptive Model")
        print("====================")
        print("Commands:")
        print("  python3 round_adaptive_model.py train  - Train model")
        print("  python3 round_adaptive_model.py eval   - Evaluate model")
