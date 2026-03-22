#!/usr/bin/env python3
"""
Strategic Prediction System for Astar Island

Key Constraints:
- 50 queries TOTAL across 5 seeds (~10 per seed)
- Each query: 15×15 viewport of 40×40 map (14% coverage)
- Stochastic: same seed gives different outcomes each query
- Must predict probability distribution for ENTIRE map

Strategy:
1. Learn hidden parameter signatures from replay data
2. Use strategic viewport placement to maximize information
3. Infer parameters from limited observations
4. Extrapolate to full map using learned patterns
"""

import json
import numpy as np
from pathlib import Path
from typing import Optional
from dataclasses import dataclass


# ============== HIDDEN PARAMETER INFERENCE ==============

@dataclass
class RoundParameters:
    """Inferred hidden parameters for a round."""
    winter_severity: float      # 0-1: How harsh are winters?
    expansion_rate: float       # 0-1: How fast do settlements spread?
    raid_intensity: float       # 0-1: How much conflict?
    trade_activity: float       # 0-1: How much trading?
    reclamation_rate: float     # 0-1: How fast do ruins get reclaimed?

    # Derived
    settlement_survival_rate: float  # What % survive to year 50?
    port_formation_rate: float       # What % develop ports?


def infer_parameters_from_replay(replay: dict) -> RoundParameters:
    """
    Infer hidden parameters from a complete replay.
    This teaches us what parameter signatures look like.
    """
    frames = replay['frames']

    # Track metrics over time
    settlement_counts = []
    ruin_counts = []
    port_counts = []
    food_levels = []
    wealth_levels = []
    owner_changes = 0

    for i, frame in enumerate(frames):
        settlements = frame['settlements']
        grid = np.array(frame['grid'])

        alive = [s for s in settlements if s['alive']]
        settlement_counts.append(len(alive))
        ruin_counts.append(int(np.sum(grid == 3)))
        port_counts.append(sum(1 for s in alive if s['has_port']))

        if alive:
            food_levels.append(np.mean([s['food'] for s in alive]))
            wealth_levels.append(np.mean([s['wealth'] for s in alive]))

        # Count owner changes
        if i > 0:
            prev_settlements = {(s['x'], s['y']): s for s in frames[i-1]['settlements']}
            curr_settlements = {(s['x'], s['y']): s for s in settlements}
            for pos in set(prev_settlements.keys()) & set(curr_settlements.keys()):
                if prev_settlements[pos]['owner_id'] != curr_settlements[pos]['owner_id']:
                    owner_changes += 1

    # Compute parameter estimates
    initial_settlements = settlement_counts[0]
    final_settlements = settlement_counts[-1]
    max_settlements = max(settlement_counts)
    total_ruins = sum(ruin_counts)

    # Winter severity: high if many settlements die, low food
    winter_severity = 1 - (final_settlements / max(initial_settlements, 1))
    winter_severity = min(1, max(0, winter_severity))

    # Expansion rate: high if settlement count grows significantly
    expansion_rate = (max_settlements - initial_settlements) / max(initial_settlements, 1)
    expansion_rate = min(1, max(0, expansion_rate / 2))  # Normalize

    # Raid intensity: owner changes per settlement per year
    raid_intensity = owner_changes / (50 * max(initial_settlements, 1))
    raid_intensity = min(1, raid_intensity * 10)  # Scale up

    # Trade activity: wealth accumulation
    if wealth_levels:
        trade_activity = (wealth_levels[-1] - wealth_levels[0]) / 0.5
        trade_activity = min(1, max(0, trade_activity))
    else:
        trade_activity = 0

    # Reclamation rate: how fast ruins disappear
    if total_ruins > 0:
        # Average ruins that got reclaimed
        reclamation_rate = 1 - (ruin_counts[-1] / max(max(ruin_counts), 1))
    else:
        reclamation_rate = 0.5

    return RoundParameters(
        winter_severity=winter_severity,
        expansion_rate=expansion_rate,
        raid_intensity=raid_intensity,
        trade_activity=trade_activity,
        reclamation_rate=reclamation_rate,
        settlement_survival_rate=final_settlements / max(initial_settlements, 1),
        port_formation_rate=port_counts[-1] / max(final_settlements, 1) if final_settlements > 0 else 0,
    )


def infer_parameters_from_observations(observations: list[dict], initial_state: dict) -> RoundParameters:
    """
    Infer hidden parameters from LIMITED viewport observations.
    This is what we do during an active round with 50 queries.

    observations: List of simulate() results
    initial_state: From round details
    """
    if not observations:
        # Return default (neutral) parameters
        return RoundParameters(
            winter_severity=0.5,
            expansion_rate=0.3,
            raid_intensity=0.1,
            trade_activity=0.2,
            reclamation_rate=0.5,
            settlement_survival_rate=0.5,
            port_formation_rate=0.1,
        )

    # Aggregate observations
    total_settlements_seen = 0
    total_alive = 0
    total_ruins_seen = 0
    total_food = 0
    total_wealth = 0
    total_ports = 0
    n_settlements = 0

    for obs in observations:
        settlements = obs.get('settlements', [])
        grid = obs.get('grid', [])

        for s in settlements:
            total_settlements_seen += 1
            if s.get('alive', True):
                total_alive += 1
                total_food += s.get('food', 0.5)
                total_wealth += s.get('wealth', 0.2)
                n_settlements += 1
                if s.get('has_port'):
                    total_ports += 1

        # Count ruins in viewport
        for row in grid:
            total_ruins_seen += sum(1 for c in row if c == 3)

    # Estimate parameters from limited data
    if n_settlements > 0:
        avg_food = total_food / n_settlements
        avg_wealth = total_wealth / n_settlements
        survival_rate = total_alive / max(total_settlements_seen, 1)
        port_rate = total_ports / n_settlements
    else:
        avg_food = 0.5
        avg_wealth = 0.2
        survival_rate = 0.5
        port_rate = 0.1

    # Map to parameters (these mappings learned from replay analysis)
    winter_severity = 1 - avg_food  # Low food = harsh winter
    trade_activity = avg_wealth * 2  # High wealth = active trade

    return RoundParameters(
        winter_severity=min(1, max(0, winter_severity)),
        expansion_rate=0.3,  # Hard to infer from limited obs
        raid_intensity=0.1,  # Hard to infer
        trade_activity=min(1, max(0, trade_activity)),
        reclamation_rate=0.5,
        settlement_survival_rate=survival_rate,
        port_formation_rate=port_rate,
    )


# ============== STRATEGIC VIEWPORT PLACEMENT ==============

def get_strategic_viewports(initial_grid: list, initial_settlements: list,
                           budget_per_seed: int = 10) -> list[tuple]:
    """
    Decide where to place viewports strategically.

    Returns: List of (x, y, w, h) viewport specifications
    """
    grid = np.array(initial_grid)
    h, w = grid.shape

    viewports = []

    # Strategy 1: Cover settlement clusters (most dynamic areas)
    settlement_positions = [(s['x'], s['y']) for s in initial_settlements]

    if settlement_positions:
        # Find settlement clusters using simple grid-based approach
        for sx, sy in settlement_positions[:budget_per_seed // 2]:
            # Center viewport on settlement, clamped to map bounds
            vx = max(0, min(w - 15, sx - 7))
            vy = max(0, min(h - 15, sy - 7))
            viewports.append((vx, vy, 15, 15))

    # Strategy 2: Sample different regions for diversity
    # (helps detect expansion patterns)
    remaining = budget_per_seed - len(viewports)
    if remaining > 0:
        # Grid sampling
        step = max(1, 40 // (remaining + 1))
        for i in range(remaining):
            vx = (i * step + 5) % (w - 15)
            vy = (i * step + 10) % (h - 15)
            viewports.append((vx, vy, 15, 15))

    return viewports[:budget_per_seed]


def get_adaptive_viewport(observations: list[dict], initial_grid: list,
                         observed_positions: set) -> tuple:
    """
    Adaptively choose next viewport based on what we've learned.

    Strategy:
    - If we've seen high activity, explore adjacent areas
    - If we've seen little change, try different region
    """
    grid = np.array(initial_grid)
    h, w = grid.shape

    # Find unobserved regions
    all_positions = set((x, y) for x in range(0, w-14, 5) for y in range(0, h-14, 5))
    unobserved = all_positions - observed_positions

    if not unobserved:
        # All regions sampled, pick randomly
        return (np.random.randint(0, w-15), np.random.randint(0, h-15), 15, 15)

    # Prefer regions near observed activity
    if observations:
        last_obs = observations[-1]
        settlements = last_obs.get('settlements', [])
        if settlements:
            # Activity detected, explore nearby
            sx = np.mean([s['x'] for s in settlements])
            sy = np.mean([s['y'] for s in settlements])

            # Find closest unobserved position
            best_pos = min(unobserved, key=lambda p: (p[0]-sx)**2 + (p[1]-sy)**2)
            return (best_pos[0], best_pos[1], 15, 15)

    # Default: pick unobserved position
    pos = unobserved.pop()
    return (pos[0], pos[1], 15, 15)


# ============== PREDICTION BUILDING ==============

def build_prediction_from_observations(
    observations: list[dict],
    initial_state: dict,
    params: RoundParameters,
    map_width: int = 40,
    map_height: int = 40,
) -> np.ndarray:
    """
    Build H×W×6 prediction tensor from limited observations.

    Strategy:
    1. Use observed cells directly (empirical distribution)
    2. For unobserved cells, use initial state + parameter model
    3. Apply minimum probability floor (0.01)
    """
    # Initialize with informed priors based on initial state
    prediction = np.full((map_height, map_width, 6), 0.01)
    observation_counts = np.zeros((map_height, map_width))

    # Get initial terrain
    initial_grid = np.array(initial_state.get('grid', []))
    initial_settlements = {(s['x'], s['y']): s for s in initial_state.get('settlements', [])}

    # Set priors based on initial state and inferred parameters
    for y in range(map_height):
        for x in range(map_width):
            terrain = initial_grid[y, x] if y < initial_grid.shape[0] and x < initial_grid.shape[1] else 11

            if terrain == 10:  # Ocean - never changes
                prediction[y, x] = [0.95, 0.01, 0.01, 0.01, 0.01, 0.01]
            elif terrain == 5:  # Mountain - never changes
                prediction[y, x] = [0.01, 0.01, 0.01, 0.01, 0.01, 0.95]
            elif terrain == 4:  # Forest - mostly static
                prediction[y, x] = [0.05, 0.02, 0.01, 0.02, 0.88, 0.02]
            elif (x, y) in initial_settlements:
                # Settlement - use parameters to predict outcome
                s = initial_settlements[(x, y)]
                survival = params.settlement_survival_rate
                ruin_prob = (1 - survival) * params.winter_severity
                port_prob = survival * params.port_formation_rate if s.get('has_port') or terrain == 2 else survival * 0.1

                prediction[y, x] = [
                    0.05,  # Empty
                    survival * (1 - port_prob),  # Settlement
                    port_prob,  # Port
                    ruin_prob,  # Ruin
                    0.02,  # Forest (reclaim)
                    0.01,  # Mountain
                ]
            else:  # Plains - might get settlement expansion
                expansion_prob = params.expansion_rate * 0.1
                prediction[y, x] = [
                    0.85 - expansion_prob,  # Stays empty
                    expansion_prob * 0.7,  # New settlement
                    expansion_prob * 0.1,  # New port
                    0.02,  # Ruin
                    0.05,  # Forest
                    0.01,  # Mountain
                ]

    # Update with observations (empirical distribution)
    for obs in observations:
        viewport = obs.get('viewport', {})
        vx, vy = viewport.get('x', 0), viewport.get('y', 0)
        vw, vh = viewport.get('w', 15), viewport.get('h', 15)
        grid = obs.get('grid', [])

        for dy, row in enumerate(grid):
            for dx, terrain in enumerate(row):
                x, y = vx + dx, vy + dy
                if 0 <= x < map_width and 0 <= y < map_height:
                    # Convert terrain to class
                    if terrain in (0, 10, 11):
                        cls = 0
                    else:
                        cls = terrain

                    # Update prediction (weighted by observation count)
                    observation_counts[y, x] += 1
                    weight = 1.0 / observation_counts[y, x]

                    # Blend observation with prior
                    obs_dist = np.zeros(6)
                    obs_dist[cls] = 1.0
                    prediction[y, x] = (1 - weight) * prediction[y, x] + weight * obs_dist

    # Apply minimum floor and normalize
    prediction = np.maximum(prediction, 0.01)
    prediction = prediction / prediction.sum(axis=-1, keepdims=True)

    return prediction


# ============== QUERY BUDGET STRATEGY ==============

class QueryBudgetManager:
    """Manage the 50 query budget across 5 seeds."""

    def __init__(self, total_budget: int = 50, n_seeds: int = 5):
        self.total_budget = total_budget
        self.n_seeds = n_seeds
        self.queries_used = 0
        self.queries_per_seed = [0] * n_seeds

    def get_budget_per_seed(self) -> list[int]:
        """
        Allocate budget across seeds.

        Strategy options:
        1. Equal split: 10 per seed
        2. Adaptive: More to "interesting" seeds
        3. Front-loaded: More early to learn parameters
        """
        remaining = self.total_budget - self.queries_used

        # Simple equal split for now
        per_seed = remaining // self.n_seeds
        allocation = [per_seed] * self.n_seeds

        # Distribute remainder
        for i in range(remaining % self.n_seeds):
            allocation[i] += 1

        return allocation

    def use_query(self, seed_index: int) -> bool:
        """Use a query. Returns False if budget exhausted."""
        if self.queries_used >= self.total_budget:
            return False
        self.queries_used += 1
        self.queries_per_seed[seed_index] += 1
        return True

    @property
    def remaining(self) -> int:
        return self.total_budget - self.queries_used


# ============== MAIN PREDICTION WORKFLOW ==============

def predict_round(client, round_id: str, round_details: dict,
                 budget_manager: QueryBudgetManager) -> dict[int, np.ndarray]:
    """
    Main prediction workflow for a round.

    Returns: Dict mapping seed_index to H×W×6 prediction
    """
    predictions = {}
    initial_states = round_details.get('initial_states', [])
    map_width = round_details.get('map_width', 40)
    map_height = round_details.get('map_height', 40)

    for seed_idx in range(len(initial_states)):
        initial_state = initial_states[seed_idx]
        initial_grid = initial_state.get('grid', [])
        initial_settlements = initial_state.get('settlements', [])

        # Get budget for this seed
        budget = budget_manager.get_budget_per_seed()[seed_idx]

        # Get strategic viewports
        viewports = get_strategic_viewports(initial_grid, initial_settlements, budget)

        # Run simulations
        observations = []
        for vx, vy, vw, vh in viewports:
            if not budget_manager.use_query(seed_idx):
                break

            try:
                result = client.simulate(
                    round_id, seed_idx,
                    viewport_x=vx, viewport_y=vy,
                    viewport_w=vw, viewport_h=vh,
                    bypass_strict=True
                )
                observations.append(result)
            except Exception as e:
                print(f"  Seed {seed_idx} query failed: {e}")
                break

        # Infer parameters from observations
        params = infer_parameters_from_observations(observations, initial_state)

        # Build prediction
        prediction = build_prediction_from_observations(
            observations, initial_state, params, map_width, map_height
        )

        predictions[seed_idx] = prediction
        print(f"  Seed {seed_idx}: {len(observations)} observations, "
              f"survival={params.settlement_survival_rate:.2f}")

    return predictions


# ============== ANALYSIS TOOLS ==============

def analyze_parameter_distribution(data_dir: str = "replay_data"):
    """Analyze parameter distributions across all replays."""
    params_list = []

    for filepath in sorted(Path(data_dir).glob("round_*.json")):
        with open(filepath) as f:
            data = json.load(f)

        for replay in data.get('replays', []):
            if replay is None:
                continue
            params = infer_parameters_from_replay(replay)
            params_list.append({
                'round': data['round_number'],
                'sim_seed': replay.get('sim_seed'),
                **vars(params)
            })

    if not params_list:
        print("No replay data found")
        return

    # Print statistics
    print("="*60)
    print("HIDDEN PARAMETER DISTRIBUTION (from replay data)")
    print("="*60)

    param_names = ['winter_severity', 'expansion_rate', 'raid_intensity',
                   'trade_activity', 'reclamation_rate', 'settlement_survival_rate']

    for name in param_names:
        values = [p[name] for p in params_list]
        print(f"\n{name}:")
        print(f"  Mean: {np.mean(values):.3f}")
        print(f"  Std:  {np.std(values):.3f}")
        print(f"  Min:  {np.min(values):.3f}")
        print(f"  Max:  {np.max(values):.3f}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "analyze-params":
        analyze_parameter_distribution()
    else:
        print("Strategic Prediction System")
        print("===========================")
        print("Commands:")
        print("  python3 strategic_prediction.py analyze-params  - Analyze parameter distributions")
        print("")
        print("Usage in code:")
        print("  from strategic_prediction import predict_round, QueryBudgetManager")
        print("  budget = QueryBudgetManager(total_budget=50)")
        print("  predictions = predict_round(client, round_id, details, budget)")
