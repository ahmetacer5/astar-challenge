# Astar Island Challenge

Prediction system for the NM i AI 2026 Astar Island challenge.

## Overview

Astar Island simulates a Norse civilization over 50 years with stochastic dynamics. The goal is to predict the final terrain probability distribution from limited observations.

### Key Constraints
- 5 seeds per round, 50 queries total (10 per seed)
- 15×15 viewport of 40×40 map (14% coverage per query)
- Stochastic simulation: same seed produces different outcomes each run
- Must predict probability distribution for entire map

### Terrain Classes
| Class | Code | Description |
|-------|------|-------------|
| 0 | Empty/Ocean/Plains | Static terrain |
| 1 | Settlement | Active settlement |
| 2 | Port | Coastal settlement with port |
| 3 | Ruin | Collapsed settlement |
| 4 | Forest | Natural terrain |
| 5 | Mountain | Static terrain |

## Files

### Core Modules
- `api_client.py` - API client with request/response logging
- `learned_model.py` - Cell-level transition probability model
- `round_adaptive_model.py` - Round-type aware prediction (STABLE/MODERATE/CHAOTIC)
- `strategic_prediction.py` - Strategic viewport placement and parameter inference
- `phase_identification.py` - Simulation phase analysis (Growth/Conflict/Trade/Winter/Environment)
- `replay_data.py` - Replay data fetcher and analysis tools

### Utilities
- `analysis.py` - Ground truth and prediction analysis
- `visualization.py` - Map visualization
- `visualize_mechanics.py` - Simulation mechanics visualization
- `explore.py` - Interactive exploration tools

### Tests
- `test_api.py` - API endpoint tests
- `test_strict.py` - Strict mode dialog tests

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Set API token
export AINM_TOKEN='your-jwt-token'
```

## Usage

### Fetch Replay Data
```bash
# List completed rounds
python3 replay_data.py list

# Fetch all completed rounds with replays
python3 replay_data.py fetch-all-replays
```

### Train Model
```bash
# Train learned model
python3 learned_model.py train

# Train round-adaptive model
python3 round_adaptive_model.py train
```

### Make Predictions
```python
from learned_model import AstarPredictor

model = AstarPredictor()
model.load("astar_model.npz")

# Predict from initial state
prediction = model.predict(initial_grid, initial_settlements)
# Returns: H×W×6 probability tensor
```

### Submit Predictions
```python
from api_client import get_client

client = get_client(token)
client.submit(round_id, seed_index, prediction.tolist())
```

## Model Architecture

The prediction model uses:
1. **Cell-level features**: terrain type, coastal flag, distance to settlements
2. **Settlement features**: population bucket, food bucket (from replay frame 0)
3. **Neighborhood features**: neighbor types, settlement strength
4. **Context grouping**: Similar cells grouped for transition probability learning

### Round-Type Adaptation
Rounds are classified by activity level:
- **STABLE**: High survival rate, low dynamics
- **MODERATE**: Average activity
- **CHAOTIC**: High expansion/collapse, harder to predict

## Scoring

Score = 100 × exp(-3 × weighted_KL)

Where weighted_KL is the entropy-weighted KL divergence between prediction and ground truth.

**Requirements:**
- Min probability per class: 0.01
- Sum to 1.0 per cell
- Shape: H×W×6

## API Reference

See `api_client.py` for full API documentation. Key endpoints:
- `GET /astar-island/rounds` - List all rounds
- `GET /astar-island/rounds/{id}` - Get round details with initial states
- `POST /astar-island/simulate` - Run simulation query
- `POST /astar-island/submit` - Submit prediction
- `POST /astar-island/replay` - Get full 51-frame replay
- `GET /astar-island/analysis` - Get ground truth and scores
