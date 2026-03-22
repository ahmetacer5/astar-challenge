#!/usr/bin/env python3
"""
Astar Island Explorer

Main script for exploring rounds, running simulations, and analyzing results.
Does NOT submit predictions - only for exploration and analysis.
"""

import os
import sys
import json
from typing import Optional

import numpy as np

from api_client import AstarIslandClient, logger, APIError, get_client
from analysis import RoundAnalyzer, create_uniform_prediction, apply_initial_state
from visualization import (
    print_grid, print_settlements, print_round_summary,
    print_leaderboard, print_observation_coverage, print_class_grid
)


def explore_rounds(client: AstarIslandClient):
    """List and display all rounds."""
    print("\nFetching rounds...")
    rounds = client.get_rounds()

    print(f"\nFound {len(rounds)} rounds:")
    for r in rounds:
        status_emoji = {
            "pending": "⏳",
            "active": "🟢",
            "scoring": "⚡",
            "completed": "✅"
        }.get(r.get("status"), "❓")

        print(f"  {status_emoji} Round #{r.get('round_number')}: {r.get('status')} "
              f"({r.get('map_width')}×{r.get('map_height')})")

    return rounds


def explore_active_round(client: AstarIslandClient) -> Optional[dict]:
    """Get and display active round details."""
    active = client.get_active_round()

    if not active:
        print("\n⚠️  No active round found.")
        return None

    print_round_summary(active)

    # Get detailed info
    details = client.get_round_details(active["id"])

    print(f"\nInitial states for {details.get('seeds_count', 5)} seeds:")
    for i, state in enumerate(details.get("initial_states", [])):
        grid = state.get("grid", [])
        settlements = state.get("settlements", [])
        print(f"\n  Seed {i}: {len(settlements)} initial settlements")
        if grid and len(grid) <= 20:  # Only print small grids
            print_grid(grid, title=f"Seed {i} Initial State")

    return details


def check_budget(client: AstarIslandClient):
    """Check and display query budget."""
    try:
        budget = client.get_budget()
        print(f"\n📊 Budget: {budget['queries_used']}/{budget['queries_max']} queries used")
        remaining = budget['queries_max'] - budget['queries_used']
        print(f"   Remaining: {remaining} queries")
        return budget
    except APIError as e:
        if e.status_code == 403:
            print("\n⚠️  Not on a team - cannot check budget")
        else:
            print(f"\n❌ Error checking budget: {e}")
        return None


def run_single_simulation(client: AstarIslandClient, round_id: str, seed_index: int,
                          x: int = 0, y: int = 0, w: int = 15, h: int = 15):
    """Run a single simulation and display results."""
    print(f"\nSimulating seed {seed_index} at viewport ({x},{y}) {w}×{h}...")

    try:
        result = client.simulate(round_id, seed_index, x, y, w, h)

        print(f"✓ Simulation complete")
        print(f"  Queries: {result['queries_used']}/{result['queries_max']}")
        print(f"  Viewport: {result['viewport']}")
        print(f"  Full map: {result['width']}×{result['height']}")

        # Show the grid
        print_grid(result['grid'], title="Viewport Result")
        print_settlements(result.get('settlements', []), title="Settlements in Viewport")

        return result

    except APIError as e:
        print(f"\n❌ Simulation failed: {e}")
        return None


def analyze_completed_round(client: AstarIslandClient, round_id: str):
    """Analyze a completed round with ground truth comparison."""
    print(f"\nAnalyzing round {round_id}...")

    for seed_idx in range(5):
        try:
            analysis = client.get_analysis(round_id, seed_idx)
            print(f"\n  Seed {seed_idx}:")
            print(f"    Score: {analysis.get('score', 'N/A')}")
            print(f"    Dimensions: {analysis.get('width')}×{analysis.get('height')}")

            # Could add more detailed analysis here
            if analysis.get("ground_truth"):
                gt = np.array(analysis["ground_truth"])
                entropy = -np.sum(gt * np.log(np.clip(gt, 1e-10, 1)), axis=-1)
                dynamic_cells = np.sum(entropy > 0.1)
                print(f"    Dynamic cells: {dynamic_cells}")

        except APIError as e:
            print(f"\n  Seed {seed_idx}: {e}")


def view_my_rounds(client: AstarIslandClient):
    """View team's round history."""
    try:
        my_rounds = client.get_my_rounds()
        print(f"\n📋 Your team's rounds ({len(my_rounds)} total):")

        for r in my_rounds:
            score = r.get('round_score')
            score_str = f"{score:.2f}" if score is not None else "N/A"
            rank = r.get('rank')
            rank_str = f"#{rank}" if rank is not None else "N/A"

            print(f"  Round #{r.get('round_number')}: "
                  f"Score={score_str} Rank={rank_str} "
                  f"Submitted={r.get('seeds_submitted', 0)}/5 "
                  f"Queries={r.get('queries_used', 0)}/{r.get('queries_max', 50)}")

        return my_rounds

    except APIError as e:
        if e.status_code == 403:
            print("\n⚠️  Not on a team")
        else:
            print(f"\n❌ Error: {e}")
        return []


def view_leaderboard(client: AstarIslandClient):
    """View and display leaderboard."""
    leaderboard = client.get_leaderboard()
    print_leaderboard(leaderboard)
    return leaderboard


def interactive_explore(client: AstarIslandClient):
    """Interactive exploration mode."""
    print("\n" + "=" * 50)
    print("ASTAR ISLAND EXPLORER")
    print("=" * 50)

    while True:
        print("\nOptions:")
        print("  1. List all rounds")
        print("  2. View active round details")
        print("  3. Check query budget")
        print("  4. Run simulation (uses 1 query)")
        print("  5. View leaderboard")
        print("  6. View my rounds")
        print("  7. Analyze completed round")
        print("  8. Save API log")
        print("  0. Exit")

        choice = input("\nChoice: ").strip()

        if choice == "0":
            break
        elif choice == "1":
            explore_rounds(client)
        elif choice == "2":
            explore_active_round(client)
        elif choice == "3":
            check_budget(client)
        elif choice == "4":
            active = client.get_active_round()
            if active:
                seed = int(input("Seed index (0-4): "))
                x = int(input("Viewport X (default 0): ") or "0")
                y = int(input("Viewport Y (default 0): ") or "0")
                run_single_simulation(client, active["id"], seed, x, y)
            else:
                print("No active round")
        elif choice == "5":
            view_leaderboard(client)
        elif choice == "6":
            view_my_rounds(client)
        elif choice == "7":
            round_id = input("Round ID: ").strip()
            analyze_completed_round(client, round_id)
        elif choice == "8":
            logger.save_to_file("api_log.json")
            print("Saved to api_log.json")

    print("\nAPI call summary:")
    logger.print_summary()


def main():
    """Main entry point."""
    token = os.environ.get("AINM_TOKEN")

    if not token:
        print("⚠️  AINM_TOKEN environment variable not set")
        print("   Set it with: export AINM_TOKEN='your-jwt-token'")
        print("   Get token from browser cookies after logging in at app.ainm.no")
        return

    client = get_client(token)

    if len(sys.argv) > 1:
        cmd = sys.argv[1]
        if cmd == "rounds":
            explore_rounds(client)
        elif cmd == "active":
            explore_active_round(client)
        elif cmd == "budget":
            check_budget(client)
        elif cmd == "leaderboard":
            view_leaderboard(client)
        elif cmd == "my-rounds":
            view_my_rounds(client)
        elif cmd == "simulate":
            active = client.get_active_round()
            if active:
                seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
                run_single_simulation(client, active["id"], seed)
        else:
            print(f"Unknown command: {cmd}")
            print("Commands: rounds, active, budget, leaderboard, my-rounds, simulate")
    else:
        interactive_explore(client)


if __name__ == "__main__":
    main()
