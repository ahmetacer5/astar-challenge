#!/usr/bin/env python3
"""
Phase Identification from Replay Data

Since we only observe end-of-year states (not individual phases),
we infer phase activity by analyzing year-over-year changes.

The 5 phases per year:
1. GROWTH    - New settlements, population increase, port development
2. CONFLICT  - Raids, faction changes, defense damage
3. TRADE     - Wealth increase (ports), technology diffusion
4. WINTER    - Food loss, settlements collapse to ruins
5. ENVIRONMENT - Ruins reclaimed or become forest/plains
"""

import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
import warnings
warnings.filterwarnings('ignore')


@dataclass
class YearTransition:
    """Features extracted from year-to-year transition."""
    year: int

    # Settlement counts
    settlements_start: int
    settlements_end: int
    settlements_delta: int
    new_settlements: int
    died_settlements: int

    # Ruins
    ruins_start: int
    ruins_end: int
    ruins_delta: int

    # Population/resources (averages for surviving settlements)
    avg_pop_delta: float
    avg_food_delta: float
    avg_wealth_delta: float
    avg_defense_delta: float

    # Faction changes (conflict indicator)
    owner_changes: int

    # Port activity
    ports_start: int
    ports_end: int
    new_ports: int

    # Grid changes
    cells_changed: int
    settlements_to_ruins: int  # Winter collapse
    ruins_to_settlements: int  # Environment reclaim
    ruins_to_forest: int       # Environment reclaim

    # Derived phase indicators
    growth_score: float = 0.0
    conflict_score: float = 0.0
    trade_score: float = 0.0
    winter_score: float = 0.0
    environment_score: float = 0.0


def extract_year_features(frame0: dict, frame1: dict) -> YearTransition:
    """Extract transition features between two consecutive frames."""

    g0 = np.array(frame0['grid'])
    g1 = np.array(frame1['grid'])

    s0 = {(s['x'], s['y']): s for s in frame0['settlements']}
    s1 = {(s['x'], s['y']): s for s in frame1['settlements']}

    alive0 = {pos: s for pos, s in s0.items() if s['alive']}
    alive1 = {pos: s for pos, s in s1.items() if s['alive']}

    # New and died settlements
    new_positions = set(s1.keys()) - set(s0.keys())
    died_positions = set(alive0.keys()) - set(alive1.keys())

    # Resource changes for surviving settlements
    surviving = set(alive0.keys()) & set(alive1.keys())
    pop_deltas = [s1[p]['population'] - s0[p]['population'] for p in surviving]
    food_deltas = [s1[p]['food'] - s0[p]['food'] for p in surviving]
    wealth_deltas = [s1[p]['wealth'] - s0[p]['wealth'] for p in surviving]
    defense_deltas = [s1[p]['defense'] - s0[p]['defense'] for p in surviving]

    # Owner changes
    owner_changes = sum(1 for p in surviving if s0[p]['owner_id'] != s1[p]['owner_id'])

    # Ports
    ports0 = sum(1 for s in alive0.values() if s['has_port'])
    ports1 = sum(1 for s in alive1.values() if s['has_port'])
    new_ports = sum(1 for p in surviving if not s0[p]['has_port'] and s1[p]['has_port'])

    # Grid terrain changes
    # Settlement (1) -> Ruin (3): Winter collapse
    # Ruin (3) -> Settlement (1): Environment reclaim
    # Ruin (3) -> Forest (4): Environment reclaim
    settlements_to_ruins = np.sum((g0 == 1) & (g1 == 3))
    ruins_to_settlements = np.sum((g0 == 3) & (g1 == 1))
    ruins_to_forest = np.sum((g0 == 3) & (g1 == 4))

    # Count ruins
    ruins0 = np.sum(g0 == 3)
    ruins1 = np.sum(g1 == 3)

    return YearTransition(
        year=frame0['step'],
        settlements_start=len(alive0),
        settlements_end=len(alive1),
        settlements_delta=len(alive1) - len(alive0),
        new_settlements=len(new_positions),
        died_settlements=len(died_positions),
        ruins_start=int(ruins0),
        ruins_end=int(ruins1),
        ruins_delta=int(ruins1 - ruins0),
        avg_pop_delta=np.mean(pop_deltas) if pop_deltas else 0,
        avg_food_delta=np.mean(food_deltas) if food_deltas else 0,
        avg_wealth_delta=np.mean(wealth_deltas) if wealth_deltas else 0,
        avg_defense_delta=np.mean(defense_deltas) if defense_deltas else 0,
        owner_changes=owner_changes,
        ports_start=ports0,
        ports_end=ports1,
        new_ports=new_ports,
        cells_changed=int(np.sum(g0 != g1)),
        settlements_to_ruins=int(settlements_to_ruins),
        ruins_to_settlements=int(ruins_to_settlements),
        ruins_to_forest=int(ruins_to_forest),
    )


def compute_phase_scores(t: YearTransition) -> YearTransition:
    """
    Compute phase activity scores from transition features.

    These are heuristic scores indicating how active each phase was.
    Higher score = more activity in that phase.
    """

    # GROWTH: new settlements, population increase, new ports
    t.growth_score = (
        t.new_settlements * 2.0 +
        max(0, t.avg_pop_delta) * 5.0 +
        t.new_ports * 1.5 +
        max(0, t.settlements_delta) * 1.0
    )

    # CONFLICT: owner changes, defense decrease, deaths without ruins increase
    t.conflict_score = (
        t.owner_changes * 3.0 +
        max(0, -t.avg_defense_delta) * 5.0 +
        # Deaths not explained by winter (no ruin increase)
        max(0, t.died_settlements - t.settlements_to_ruins) * 2.0
    )

    # TRADE: wealth increase (especially with ports)
    t.trade_score = (
        max(0, t.avg_wealth_delta) * 10.0 +
        t.ports_end * 0.5 +  # More ports = more trade potential
        max(0, t.avg_food_delta) * 2.0  # Trade also generates food
    )

    # WINTER: food decrease, settlements collapse to ruins
    t.winter_score = (
        max(0, -t.avg_food_delta) * 5.0 +
        t.settlements_to_ruins * 3.0 +
        max(0, t.ruins_delta) * 2.0
    )

    # ENVIRONMENT: ruins reclaimed or become forest
    t.environment_score = (
        t.ruins_to_settlements * 3.0 +
        t.ruins_to_forest * 2.0 +
        max(0, -t.ruins_delta) * 1.0
    )

    return t


def extract_replay_features(replay: dict) -> list[YearTransition]:
    """Extract all year transitions from a replay."""
    frames = replay['frames']
    transitions = []

    for i in range(len(frames) - 1):
        t = extract_year_features(frames[i], frames[i + 1])
        t = compute_phase_scores(t)
        transitions.append(t)

    return transitions


def transitions_to_matrix(transitions: list[YearTransition]) -> np.ndarray:
    """Convert transitions to feature matrix for ML."""
    features = []
    for t in transitions:
        features.append([
            t.settlements_delta,
            t.new_settlements,
            t.died_settlements,
            t.ruins_delta,
            t.avg_pop_delta,
            t.avg_food_delta,
            t.avg_wealth_delta,
            t.avg_defense_delta,
            t.owner_changes,
            t.new_ports,
            t.cells_changed,
            t.settlements_to_ruins,
            t.ruins_to_settlements,
            t.ruins_to_forest,
        ])
    return np.array(features)


def phase_scores_to_matrix(transitions: list[YearTransition]) -> np.ndarray:
    """Extract phase scores as matrix."""
    scores = []
    for t in transitions:
        scores.append([
            t.growth_score,
            t.conflict_score,
            t.trade_score,
            t.winter_score,
            t.environment_score,
        ])
    return np.array(scores)


def analyze_round_phases(round_data: dict) -> dict:
    """Analyze phase patterns across all seeds in a round."""
    results = {
        'round_number': round_data.get('round_number'),
        'seeds': []
    }

    for seed_idx, replay in enumerate(round_data.get('replays', [])):
        if replay is None:
            continue

        transitions = extract_replay_features(replay)
        phase_scores = phase_scores_to_matrix(transitions)

        # Normalize scores per year (softmax-like)
        phase_probs = phase_scores / (phase_scores.sum(axis=1, keepdims=True) + 1e-6)

        # Dominant phase per year
        phase_names = ['growth', 'conflict', 'trade', 'winter', 'environment']
        dominant = [phase_names[i] for i in np.argmax(phase_scores, axis=1)]

        # Phase activity over time (sum of scores)
        total_by_phase = phase_scores.sum(axis=0)

        seed_result = {
            'seed_index': seed_idx,
            'sim_seed': replay.get('sim_seed'),
            'phase_totals': dict(zip(phase_names, total_by_phase.tolist())),
            'dominant_phases': dominant,
            'phase_scores': phase_scores.tolist(),
        }
        results['seeds'].append(seed_result)

    return results


def print_phase_analysis(results: dict):
    """Print phase analysis results."""
    print(f"\n{'='*60}")
    print(f"PHASE ANALYSIS - Round #{results['round_number']}")
    print(f"{'='*60}")

    phase_names = ['growth', 'conflict', 'trade', 'winter', 'environment']

    for seed in results['seeds']:
        print(f"\nSeed {seed['seed_index']} (sim_seed: {seed['sim_seed']}):")

        # Phase totals
        totals = seed['phase_totals']
        total_sum = sum(totals.values())
        print("  Phase activity (% of total):")
        for phase in phase_names:
            pct = totals[phase] / total_sum * 100 if total_sum > 0 else 0
            bar = '█' * int(pct / 2)
            print(f"    {phase:12s}: {pct:5.1f}% {bar}")

        # Dominant phase timeline (every 10 years)
        dominant = seed['dominant_phases']
        print("  Dominant phase timeline:")
        for i in range(0, 50, 10):
            phases_in_decade = dominant[i:i+10]
            from collections import Counter
            counts = Counter(phases_in_decade)
            most_common = counts.most_common(1)[0][0]
            print(f"    Years {i:2d}-{i+9:2d}: {most_common}")


# ============== ML METHODS FOR PHASE IDENTIFICATION ==============

def prepare_ml_dataset(data_dir: str = "replay_data") -> tuple:
    """
    Prepare dataset for ML phase identification.

    Returns:
        X: Feature matrix (n_samples, n_features)
        Y: Phase score matrix (n_samples, 5) - can be used as soft labels
        metadata: List of (round_number, seed_index, year) tuples
    """
    X_all = []
    Y_all = []
    metadata = []

    for filepath in sorted(Path(data_dir).glob("round_*.json")):
        with open(filepath) as f:
            data = json.load(f)

        round_num = data.get('round_number')

        for seed_idx, replay in enumerate(data.get('replays', [])):
            if replay is None:
                continue

            transitions = extract_replay_features(replay)
            X = transitions_to_matrix(transitions)
            Y = phase_scores_to_matrix(transitions)

            X_all.append(X)
            Y_all.append(Y)

            for year in range(len(transitions)):
                metadata.append((round_num, seed_idx, year))

    return np.vstack(X_all), np.vstack(Y_all), metadata


def suggest_ml_methods():
    """Print suggested ML methods for phase identification."""
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║         ML METHODS FOR PHASE IDENTIFICATION                          ║
╚══════════════════════════════════════════════════════════════════════╝

PROBLEM FORMULATION:
  - Input: Year-over-year transition features (14 features)
  - Output: Phase activity scores/probabilities (5 phases)
  - Type: Multi-label regression OR soft classification

══════════════════════════════════════════════════════════════════════

METHOD 1: UNSUPERVISED CLUSTERING (Recommended to start)
─────────────────────────────────────────────────────────
  • K-Means with k=5 (one cluster per phase type)
  • Gaussian Mixture Models (GMM) for soft assignments
  • DBSCAN to find natural phase groupings

  Pros: No labels needed, discovers natural patterns
  Cons: Clusters may not align with phase semantics

  Code:
  ```python
  from sklearn.cluster import KMeans, DBSCAN
  from sklearn.mixture import GaussianMixture

  X, Y, meta = prepare_ml_dataset()
  X_norm = (X - X.mean(0)) / (X.std(0) + 1e-6)

  # K-Means
  kmeans = KMeans(n_clusters=5, random_state=42)
  clusters = kmeans.fit_predict(X_norm)

  # GMM for soft assignments
  gmm = GaussianMixture(n_components=5, random_state=42)
  soft_labels = gmm.fit(X_norm).predict_proba(X_norm)
  ```

══════════════════════════════════════════════════════════════════════

METHOD 2: MULTI-OUTPUT REGRESSION
─────────────────────────────────
  • Random Forest Regressor (interpret feature importance)
  • Gradient Boosting (XGBoost/LightGBM)
  • Neural Network with 5-output softmax

  Target: Phase scores (Y matrix) - treat as soft labels

  Code:
  ```python
  from sklearn.ensemble import RandomForestRegressor
  from sklearn.multioutput import MultiOutputRegressor

  X, Y, meta = prepare_ml_dataset()
  Y_norm = Y / (Y.sum(axis=1, keepdims=True) + 1e-6)  # Normalize to probs

  model = MultiOutputRegressor(RandomForestRegressor(n_estimators=100))
  model.fit(X, Y_norm)

  # Feature importance per phase
  for i, phase in enumerate(['growth', 'conflict', 'trade', 'winter', 'env']):
      imp = model.estimators_[i].feature_importances_
      print(f"{phase}: {imp}")
  ```

══════════════════════════════════════════════════════════════════════

METHOD 3: SEQUENCE MODELS (Best for temporal patterns)
──────────────────────────────────────────────────────
  • LSTM/GRU to capture year-over-year dependencies
  • Transformer encoder for attention over years
  • Hidden Markov Model (HMM) for phase transitions

  Input: Sequence of 50 transitions per simulation
  Output: Phase probabilities at each timestep

  Code (PyTorch LSTM):
  ```python
  import torch
  import torch.nn as nn

  class PhaseLSTM(nn.Module):
      def __init__(self, input_dim=14, hidden_dim=64, n_phases=5):
          super().__init__()
          self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
          self.fc = nn.Linear(hidden_dim, n_phases)

      def forward(self, x):
          out, _ = self.lstm(x)  # (batch, seq, hidden)
          return torch.softmax(self.fc(out), dim=-1)

  # Shape: (n_simulations, 50, 14) -> (n_simulations, 50, 5)
  ```

══════════════════════════════════════════════════════════════════════

METHOD 4: HIDDEN MARKOV MODEL (HMM)
───────────────────────────────────
  • States = 5 phases
  • Observations = transition features
  • Learn transition probabilities between phases

  Great for: Understanding phase sequencing patterns

  Code:
  ```python
  from hmmlearn import hmm

  X, Y, meta = prepare_ml_dataset()
  X_norm = (X - X.mean(0)) / (X.std(0) + 1e-6)

  model = hmm.GaussianHMM(n_components=5, n_iter=100)
  model.fit(X_norm)

  # Get most likely phase sequence
  states = model.predict(X_norm)

  # Transition matrix between phases
  print(model.transmat_)
  ```

══════════════════════════════════════════════════════════════════════

RECOMMENDED APPROACH:
─────────────────────
1. Start with K-Means/GMM clustering to understand data structure
2. Use Random Forest regression to identify important features per phase
3. Apply LSTM for temporal modeling if phase sequence matters
4. Use HMM to understand phase transition probabilities

FEATURE ENGINEERING IDEAS:
─────────────────────────
• Rolling statistics (avg over last 5 years)
• Seasonal patterns (early/mid/late game indicators)
• Interaction features (ports × wealth_delta for trade)
• Map-level features (distance to coast, forest density)
""")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "analyze":
        # Analyze specific round
        round_file = sys.argv[2] if len(sys.argv) > 2 else "replay_data/round_022_a8be24e1.json"
        with open(round_file) as f:
            data = json.load(f)
        results = analyze_round_phases(data)
        print_phase_analysis(results)

    elif len(sys.argv) > 1 and sys.argv[1] == "ml":
        suggest_ml_methods()

    elif len(sys.argv) > 1 and sys.argv[1] == "prepare":
        X, Y, meta = prepare_ml_dataset()
        print(f"Dataset prepared:")
        print(f"  X shape: {X.shape} (samples × features)")
        print(f"  Y shape: {Y.shape} (samples × phases)")
        np.savez("phase_ml_data.npz", X=X, Y=Y, metadata=meta)
        print(f"  Saved to phase_ml_data.npz")

    else:
        print("Phase Identification Tool")
        print("=========================")
        print("Commands:")
        print("  python3 phase_identification.py analyze [file]  - Analyze phases in a round")
        print("  python3 phase_identification.py ml              - Show ML method suggestions")
        print("  python3 phase_identification.py prepare         - Prepare ML dataset")
