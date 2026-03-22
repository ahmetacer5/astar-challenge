"""
Visualization Utilities for Astar Island

ASCII and terminal-based visualization for grids, predictions, and analysis.
"""

import numpy as np
from typing import Optional


# Terrain display characters
TERRAIN_CHARS = {
    0: ".",   # Empty
    1: "S",   # Settlement
    2: "P",   # Port
    3: "R",   # Ruin
    4: "F",   # Forest
    5: "M",   # Mountain
    10: "~",  # Ocean
    11: ".",  # Plains
}

# Class display characters (for predictions)
CLASS_CHARS = {
    0: ".",   # Empty/Ocean/Plains
    1: "S",   # Settlement
    2: "P",   # Port
    3: "R",   # Ruin
    4: "F",   # Forest
    5: "M",   # Mountain
}

# ANSI colors
COLORS = {
    "reset": "\033[0m",
    "ocean": "\033[34m",      # Blue
    "plains": "\033[33m",     # Yellow
    "forest": "\033[32m",     # Green
    "mountain": "\033[37m",   # White
    "settlement": "\033[31m", # Red
    "port": "\033[35m",       # Magenta
    "ruin": "\033[90m",       # Gray
}


def terrain_to_char(code: int) -> str:
    """Convert terrain code to display character."""
    return TERRAIN_CHARS.get(code, "?")


def class_to_char(class_idx: int) -> str:
    """Convert class index to display character."""
    return CLASS_CHARS.get(class_idx, "?")


def colorize_terrain(code: int) -> str:
    """Get ANSI color for terrain code."""
    if code == 10:
        return COLORS["ocean"]
    elif code == 11:
        return COLORS["plains"]
    elif code == 4:
        return COLORS["forest"]
    elif code == 5:
        return COLORS["mountain"]
    elif code == 1:
        return COLORS["settlement"]
    elif code == 2:
        return COLORS["port"]
    elif code == 3:
        return COLORS["ruin"]
    return ""


def print_grid(grid: list[list[int]], title: str = "", use_color: bool = True,
               highlight_viewport: Optional[tuple[int, int, int, int]] = None):
    """
    Print a terrain grid to terminal.

    Args:
        grid: 2D array of terrain codes
        title: Optional title
        use_color: Use ANSI colors
        highlight_viewport: Optional (x, y, w, h) to highlight
    """
    if title:
        print(f"\n{title}")
        print("=" * len(title))

    reset = COLORS["reset"] if use_color else ""

    for y, row in enumerate(grid):
        line = ""
        for x, code in enumerate(row):
            char = terrain_to_char(code)

            # Check if in viewport
            in_viewport = False
            if highlight_viewport:
                vx, vy, vw, vh = highlight_viewport
                in_viewport = vx <= x < vx + vw and vy <= y < vy + vh

            if use_color:
                color = colorize_terrain(code)
                if in_viewport:
                    line += f"\033[7m{color}{char}{reset}"  # Inverted for highlight
                else:
                    line += f"{color}{char}{reset}"
            else:
                line += char

        print(line)


def print_class_grid(class_grid: list[list[int]], title: str = ""):
    """Print a class index grid (from predictions)."""
    if title:
        print(f"\n{title}")
        print("=" * len(title))

    for row in class_grid:
        print("".join(class_to_char(c) for c in row))


def print_prediction_confidence(confidence_grid: np.ndarray, title: str = "",
                                threshold: float = 0.5):
    """
    Print prediction confidence as visual grid.

    High confidence: █
    Medium confidence: ▓
    Low confidence: ░
    Very low: ·
    """
    if title:
        print(f"\n{title}")
        print("=" * len(title))

    for row in confidence_grid:
        line = ""
        for conf in row:
            if conf >= 0.9:
                line += "█"
            elif conf >= 0.7:
                line += "▓"
            elif conf >= threshold:
                line += "░"
            else:
                line += "·"
        print(line)


def print_observation_coverage(coverage: np.ndarray, title: str = ""):
    """Print observation count per cell."""
    if title:
        print(f"\n{title}")
        print("=" * len(title))

    max_obs = coverage.max()
    for row in coverage:
        line = ""
        for count in row:
            if count == 0:
                line += "."
            elif count < max_obs * 0.25:
                line += "░"
            elif count < max_obs * 0.5:
                line += "▒"
            elif count < max_obs * 0.75:
                line += "▓"
            else:
                line += "█"
        print(line)


def print_prediction_diff(prediction: np.ndarray, ground_truth: np.ndarray,
                          title: str = ""):
    """
    Print difference between prediction and ground truth.

    Shows argmax comparison:
    ✓ = match, × = mismatch
    """
    if title:
        print(f"\n{title}")
        print("=" * len(title))

    pred_argmax = np.argmax(prediction, axis=-1)
    truth_argmax = np.argmax(ground_truth, axis=-1)

    matches = 0
    total = 0

    for y in range(prediction.shape[0]):
        line = ""
        for x in range(prediction.shape[1]):
            if pred_argmax[y, x] == truth_argmax[y, x]:
                line += "✓"
                matches += 1
            else:
                line += "×"
            total += 1
        print(line)

    print(f"\nAccuracy: {matches}/{total} ({100*matches/total:.1f}%)")


def format_settlement_info(settlement: dict) -> str:
    """Format settlement info as string."""
    parts = [f"({settlement['x']},{settlement['y']})"]

    if "population" in settlement:
        parts.append(f"pop={settlement['population']:.1f}")
    if "food" in settlement:
        parts.append(f"food={settlement['food']:.1f}")
    if "wealth" in settlement:
        parts.append(f"wealth={settlement['wealth']:.1f}")
    if "defense" in settlement:
        parts.append(f"def={settlement['defense']:.1f}")
    if settlement.get("has_port"):
        parts.append("PORT")
    if not settlement.get("alive", True):
        parts.append("DEAD")

    return " ".join(parts)


def print_settlements(settlements: list[dict], title: str = ""):
    """Print settlement list."""
    if title:
        print(f"\n{title}")
        print("-" * len(title))

    if not settlements:
        print("  (none)")
        return

    for s in settlements:
        print(f"  {format_settlement_info(s)}")


def print_round_summary(round_data: dict):
    """Print comprehensive round summary."""
    print("\n" + "=" * 50)
    print(f"Round #{round_data.get('round_number', '?')}: {round_data.get('status', '?')}")
    print("=" * 50)

    print(f"ID: {round_data.get('id')}")
    print(f"Map: {round_data.get('map_width')}×{round_data.get('map_height')}")
    print(f"Seeds: {round_data.get('seeds_count', 5)}")

    if round_data.get('started_at'):
        print(f"Started: {round_data['started_at']}")
    if round_data.get('closes_at'):
        print(f"Closes: {round_data['closes_at']}")

    # Team-specific info
    if round_data.get('round_score') is not None:
        print(f"\nYour Score: {round_data['round_score']:.2f}")
    if round_data.get('seed_scores'):
        print(f"Per-seed: {round_data['seed_scores']}")
    if round_data.get('rank') is not None:
        print(f"Rank: #{round_data['rank']} of {round_data.get('total_teams', '?')}")
    if round_data.get('queries_used') is not None:
        print(f"Queries: {round_data['queries_used']}/{round_data.get('queries_max', 50)}")


def print_leaderboard(leaderboard: list[dict], top_n: int = 10):
    """Print leaderboard table."""
    print("\n" + "=" * 60)
    print("ASTAR ISLAND LEADERBOARD")
    print("=" * 60)
    print(f"{'#':<4} {'Team':<25} {'Score':<10} {'Rounds':<8} {'Streak':<8}")
    print("-" * 60)

    for entry in leaderboard[:top_n]:
        rank = entry.get('rank', '?')
        name = entry.get('team_name', 'Unknown')[:24]
        score = entry.get('weighted_score', 0)
        rounds = entry.get('rounds_participated', 0)
        streak = entry.get('hot_streak_score', 0)

        verified = "✓" if entry.get('is_verified') else ""
        print(f"{rank:<4} {name:<25} {score:<10.2f} {rounds:<8} {streak:<8.2f} {verified}")


def create_heatmap_ascii(values: np.ndarray, title: str = "") -> str:
    """Create ASCII heatmap from 2D array."""
    if title:
        lines = [f"\n{title}", "=" * len(title)]
    else:
        lines = []

    vmin, vmax = values.min(), values.max()
    if vmax - vmin < 1e-6:
        vmax = vmin + 1

    chars = " ░▒▓█"

    for row in values:
        line = ""
        for val in row:
            idx = int((val - vmin) / (vmax - vmin) * (len(chars) - 1))
            idx = max(0, min(len(chars) - 1, idx))
            line += chars[idx]
        lines.append(line)

    return "\n".join(lines)
