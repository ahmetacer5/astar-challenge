#!/usr/bin/env python3
"""
Replay Data Fetcher

Download and analyze completed round data including ground truth.
Useful for understanding simulation patterns and training models.
"""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from api_client import AstarIslandClient, get_client, APIError


class ReplayDataFetcher:
    """Fetch and store replay data from completed rounds."""

    def __init__(self, client: AstarIslandClient, data_dir: str = "replay_data"):
        self.client = client
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)

    def get_completed_rounds(self) -> list[dict]:
        """Get all completed rounds."""
        rounds = self.client.get_rounds()
        return [r for r in rounds if r.get("status") == "completed"]

    def get_my_completed_rounds(self) -> list[dict]:
        """Get completed rounds where team participated."""
        try:
            my_rounds = self.client.get_my_rounds()
            return [r for r in my_rounds if r.get("status") == "completed" and r.get("seeds_submitted", 0) > 0]
        except APIError as e:
            if e.status_code == 403:
                print("⚠️  Not on a team - cannot fetch team rounds")
            return []

    def fetch_replay(self, round_id: str, seed_index: int) -> dict:
        """
        Fetch full simulation replay for a seed.

        Returns 51 frames (year 0-50) with grid and settlement data.
        """
        print(f"  Fetching replay for seed {seed_index}...")
        time.sleep(0.5)  # Rate limit protection (increased)
        return self.client.get_replay(round_id, seed_index)

    def fetch_round_data(self, round_id: str, include_ground_truth: bool = True,
                         include_replays: bool = False) -> dict:
        """
        Fetch complete data for a round.

        Args:
            round_id: UUID of the round
            include_ground_truth: If True, fetch ground truth (requires team membership)
            include_replays: If True, fetch full 51-frame replays for each seed

        Returns:
            Dict with round details, initial states, and optionally ground truth/replays
        """
        print(f"Fetching round {round_id[:8]}...")

        # Get round details with initial states
        details = self.client.get_round_details(round_id)

        data = {
            "round_id": round_id,
            "round_number": details.get("round_number"),
            "status": details.get("status"),
            "map_width": details.get("map_width"),
            "map_height": details.get("map_height"),
            "seeds_count": details.get("seeds_count", 5),
            "initial_states": details.get("initial_states", []),
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        }

        # Fetch ground truth for each seed (if available)
        if include_ground_truth and details.get("status") == "completed":
            data["ground_truths"] = []
            data["predictions"] = []
            data["scores"] = []

            for seed_idx in range(data["seeds_count"]):
                try:
                    analysis = self.client.get_analysis(round_id, seed_idx)
                    data["ground_truths"].append(analysis.get("ground_truth"))
                    data["predictions"].append(analysis.get("prediction"))
                    data["scores"].append(analysis.get("score"))
                    print(f"  Seed {seed_idx}: score={analysis.get('score', 'N/A')}")
                except APIError as e:
                    print(f"  Seed {seed_idx}: {e}")
                    data["ground_truths"].append(None)
                    data["predictions"].append(None)
                    data["scores"].append(None)

        # Fetch full replays (51 frames each)
        if include_replays and details.get("status") == "completed":
            data["replays"] = []
            for seed_idx in range(data["seeds_count"]):
                try:
                    replay = self.fetch_replay(round_id, seed_idx)
                    data["replays"].append(replay)
                    print(f"  Seed {seed_idx}: {len(replay.get('frames', []))} frames")
                except APIError as e:
                    print(f"  Seed {seed_idx} replay: {e}")
                    data["replays"].append(None)

        return data

    def save_round_data(self, data: dict, filename: Optional[str] = None) -> str:
        """Save round data to JSON file."""
        if filename is None:
            filename = f"round_{data['round_number']:03d}_{data['round_id'][:8]}.json"

        filepath = self.data_dir / filename
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

        print(f"✓ Saved to {filepath}")
        return str(filepath)

    def load_round_data(self, filename: str) -> dict:
        """Load round data from JSON file."""
        filepath = self.data_dir / filename
        with open(filepath) as f:
            return json.load(f)

    def fetch_all_completed(self, include_ground_truth: bool = True,
                             include_replays: bool = False) -> list[str]:
        """
        Fetch data for all completed rounds.

        Args:
            include_ground_truth: Fetch ground truth probabilities
            include_replays: Fetch full 51-frame replays (larger files)

        Returns list of saved file paths.
        """
        completed = self.get_completed_rounds()
        print(f"Found {len(completed)} completed rounds")

        saved_files = []
        for r in completed:
            round_id = r["id"]
            filename = f"round_{r['round_number']:03d}_{round_id[:8]}.json"
            filepath = self.data_dir / filename

            # Skip if already downloaded
            if filepath.exists():
                print(f"  Round #{r['round_number']}: already downloaded")
                saved_files.append(str(filepath))
                continue

            try:
                data = self.fetch_round_data(round_id, include_ground_truth, include_replays)
                saved_files.append(self.save_round_data(data, filename))
            except Exception as e:
                print(f"  Round #{r['round_number']}: error - {e}")

        return saved_files

    def retry_missing_replays(self) -> int:
        """
        Retry fetching missing replays in downloaded files.

        Returns number of replays successfully fetched.
        """
        fetched = 0
        for filepath in sorted(self.data_dir.glob("round_*.json")):
            with open(filepath) as f:
                data = json.load(f)

            replays = data.get("replays", [])
            if not replays:
                continue

            modified = False
            round_id = data["round_id"]

            for i, replay in enumerate(replays):
                if replay is None:
                    print(f"Round #{data['round_number']} seed {i}: retrying...")
                    try:
                        new_replay = self.fetch_replay(round_id, i)
                        replays[i] = new_replay
                        modified = True
                        fetched += 1
                        print(f"  ✓ Got {len(new_replay.get('frames', []))} frames")
                    except APIError as e:
                        print(f"  ✗ {e}")

            if modified:
                data["replays"] = replays
                with open(filepath, "w") as f:
                    json.dump(data, f, indent=2)
                print(f"  Saved {filepath.name}")

        return fetched

    def list_downloaded(self) -> list[str]:
        """List all downloaded round files."""
        return sorted([f.name for f in self.data_dir.glob("round_*.json")])


def analyze_ground_truth(ground_truth: list) -> dict:
    """
    Analyze a ground truth tensor.

    Returns statistics about class distributions and entropy.
    """
    gt = np.array(ground_truth)
    h, w, c = gt.shape

    # Class distribution (average probability per class)
    class_means = gt.mean(axis=(0, 1))

    # Entropy per cell
    entropy = -np.sum(gt * np.log(np.clip(gt, 1e-10, 1)), axis=-1)

    # Dynamic vs static cells
    static_threshold = 0.1
    dynamic_cells = np.sum(entropy > static_threshold)
    static_cells = h * w - dynamic_cells

    # Argmax distribution (most likely class per cell)
    argmax = np.argmax(gt, axis=-1)
    argmax_counts = np.bincount(argmax.flatten(), minlength=6)

    return {
        "shape": (h, w, c),
        "class_means": class_means.tolist(),
        "entropy_mean": float(entropy.mean()),
        "entropy_max": float(entropy.max()),
        "dynamic_cells": int(dynamic_cells),
        "static_cells": int(static_cells),
        "dynamic_ratio": float(dynamic_cells / (h * w)),
        "argmax_distribution": {
            "empty": int(argmax_counts[0]),
            "settlement": int(argmax_counts[1]),
            "port": int(argmax_counts[2]),
            "ruin": int(argmax_counts[3]),
            "forest": int(argmax_counts[4]),
            "mountain": int(argmax_counts[5]),
        }
    }


def print_round_analysis(data: dict):
    """Print analysis of a downloaded round."""
    print(f"\n{'=' * 60}")
    print(f"ROUND #{data.get('round_number', '?')} ANALYSIS")
    print(f"{'=' * 60}")

    print(f"Round ID: {data.get('round_id', 'N/A')[:8]}...")
    print(f"Map size: {data.get('map_width')}×{data.get('map_height')}")
    print(f"Seeds: {data.get('seeds_count', 5)}")

    # Initial state analysis
    initial_states = data.get("initial_states", [])
    if initial_states:
        print(f"\nInitial States:")
        for i, state in enumerate(initial_states):
            settlements = state.get("settlements", [])
            ports = sum(1 for s in settlements if s.get("has_port"))
            print(f"  Seed {i}: {len(settlements)} settlements ({ports} ports)")

    # Ground truth analysis
    ground_truths = data.get("ground_truths", [])
    scores = data.get("scores", [])

    if ground_truths and ground_truths[0]:
        print(f"\nGround Truth Analysis:")
        for i, gt in enumerate(ground_truths):
            if gt is None:
                continue
            analysis = analyze_ground_truth(gt)
            score = scores[i] if scores else None
            score_str = f"{score:.2f}" if score else "N/A"

            print(f"\n  Seed {i} (score: {score_str}):")
            print(f"    Dynamic cells: {analysis['dynamic_cells']} ({analysis['dynamic_ratio']*100:.1f}%)")
            print(f"    Entropy: mean={analysis['entropy_mean']:.3f}, max={analysis['entropy_max']:.3f}")
            print(f"    Class distribution (argmax):")
            for cls, count in analysis['argmax_distribution'].items():
                pct = count / (data['map_width'] * data['map_height']) * 100
                print(f"      {cls:<12}: {count:4d} ({pct:5.1f}%)")


def analyze_replay(replay: dict) -> dict:
    """
    Analyze a replay to understand simulation dynamics.

    Returns statistics about settlement evolution over 50 years.
    """
    frames = replay.get("frames", [])
    if not frames:
        return {}

    # Track settlements over time
    settlement_counts = []
    port_counts = []
    ruin_counts = []
    alive_counts = []
    total_population = []

    for frame in frames:
        settlements = frame.get("settlements", [])
        grid = frame.get("grid", [])

        alive = [s for s in settlements if s.get("alive", True)]
        ports = [s for s in alive if s.get("has_port")]

        settlement_counts.append(len(settlements))
        alive_counts.append(len(alive))
        port_counts.append(len(ports))
        total_population.append(sum(s.get("population", 0) for s in alive))

        # Count ruins in grid
        ruins = sum(row.count(3) for row in grid)
        ruin_counts.append(ruins)

    return {
        "frames": len(frames),
        "sim_seed": replay.get("sim_seed"),
        "initial_settlements": settlement_counts[0],
        "final_settlements": alive_counts[-1],
        "max_settlements": max(alive_counts),
        "final_ports": port_counts[-1],
        "final_ruins": ruin_counts[-1],
        "final_population": total_population[-1],
        "peak_population": max(total_population),
        "settlement_timeline": alive_counts,
        "population_timeline": total_population,
    }


def print_replay_analysis(replay: dict, seed_index: int = 0):
    """Print analysis of a simulation replay."""
    analysis = analyze_replay(replay)

    print(f"\n=== REPLAY ANALYSIS (Seed {seed_index}) ===")
    print(f"Sim seed: {analysis.get('sim_seed')}")
    print(f"Frames: {analysis.get('frames')}")
    print(f"\nSettlement Evolution:")
    print(f"  Initial: {analysis.get('initial_settlements')}")
    print(f"  Peak: {analysis.get('max_settlements')}")
    print(f"  Final: {analysis.get('final_settlements')}")
    print(f"  Ports: {analysis.get('final_ports')}")
    print(f"  Ruins: {analysis.get('final_ruins')}")
    print(f"\nPopulation:")
    print(f"  Peak: {analysis.get('peak_population', 0):.1f}")
    print(f"  Final: {analysis.get('final_population', 0):.1f}")

    # ASCII timeline
    timeline = analysis.get('settlement_timeline', [])
    if timeline:
        max_s = max(timeline) or 1
        print(f"\nSettlement count over time (0-50 years):")
        for i in range(0, 51, 5):
            bar = "█" * int(timeline[i] / max_s * 30)
            print(f"  Year {i:2d}: {timeline[i]:3d} {bar}")


def create_training_dataset(data_dir: str = "replay_data", output_file: str = "training_data.npz"):
    """
    Create a training dataset from downloaded replay data.

    Combines initial states and ground truths into numpy arrays.
    """
    data_path = Path(data_dir)
    files = sorted(data_path.glob("round_*.json"))

    if not files:
        print("No replay data found. Run fetch_all_completed() first.")
        return

    initial_grids = []
    ground_truths = []
    metadata = []

    for filepath in files:
        with open(filepath) as f:
            data = json.load(f)

        gts = data.get("ground_truths", [])
        initials = data.get("initial_states", [])

        for seed_idx, (gt, init) in enumerate(zip(gts, initials)):
            if gt is None or init is None:
                continue

            initial_grids.append(init.get("grid", []))
            ground_truths.append(gt)
            metadata.append({
                "round_number": data.get("round_number"),
                "seed_index": seed_idx,
                "score": data.get("scores", [None])[seed_idx]
            })

    if not initial_grids:
        print("No valid training data found.")
        return

    # Convert to numpy arrays
    X = np.array(initial_grids)
    Y = np.array(ground_truths)

    np.savez(output_file, X=X, Y=Y, metadata=metadata)
    print(f"✓ Created {output_file}")
    print(f"  Samples: {len(X)}")
    print(f"  X shape: {X.shape}")
    print(f"  Y shape: {Y.shape}")


def main():
    """Interactive replay data tool."""
    import sys

    token = os.environ.get("AINM_TOKEN")
    if not token:
        print("⚠️  AINM_TOKEN not set - ground truth fetching will fail")
        print("   Set with: export AINM_TOKEN='your-jwt-token'")

    client = get_client(token)
    fetcher = ReplayDataFetcher(client)

    if len(sys.argv) > 1:
        cmd = sys.argv[1]

        if cmd == "list":
            completed = fetcher.get_completed_rounds()
            print(f"Completed rounds ({len(completed)}):")
            for r in completed:
                print(f"  #{r['round_number']}: {r['id'][:8]}...")

        elif cmd == "list-downloaded":
            files = fetcher.list_downloaded()
            print(f"Downloaded rounds ({len(files)}):")
            for f in files:
                print(f"  {f}")

        elif cmd == "fetch":
            if len(sys.argv) > 2:
                round_id = sys.argv[2]
                data = fetcher.fetch_round_data(round_id)
                fetcher.save_round_data(data)
            else:
                print("Usage: replay_data.py fetch <round_id>")

        elif cmd == "fetch-all":
            fetcher.fetch_all_completed(include_replays=False)

        elif cmd == "fetch-all-replays":
            # Fetch all with full replays (larger files)
            fetcher.fetch_all_completed(include_replays=True)

        elif cmd == "retry-missing":
            # Retry fetching missing replays
            count = fetcher.retry_missing_replays()
            print(f"\n✓ Fetched {count} missing replays")

        elif cmd == "analyze":
            if len(sys.argv) > 2:
                filename = sys.argv[2]
                data = fetcher.load_round_data(filename)
                print_round_analysis(data)
            else:
                # Analyze all downloaded
                for filename in fetcher.list_downloaded():
                    data = fetcher.load_round_data(filename)
                    print_round_analysis(data)

        elif cmd == "create-dataset":
            create_training_dataset()

        elif cmd == "replay":
            # Fetch and analyze a single replay
            if len(sys.argv) > 3:
                round_id = sys.argv[2]
                seed_index = int(sys.argv[3])
                replay = client.get_replay(round_id, seed_index)
                print_replay_analysis(replay, seed_index)
            else:
                print("Usage: replay_data.py replay <round_id> <seed_index>")

        elif cmd == "fetch-replays":
            # Fetch a round with full replays
            if len(sys.argv) > 2:
                round_id = sys.argv[2]
                data = fetcher.fetch_round_data(round_id, include_replays=True)
                fetcher.save_round_data(data, f"round_replays_{round_id[:8]}.json")
            else:
                print("Usage: replay_data.py fetch-replays <round_id>")

        else:
            print(f"Unknown command: {cmd}")
            print("Commands: list, list-downloaded, fetch, fetch-all, analyze, create-dataset, replay, fetch-replays")

    else:
        print("Replay Data Tool")
        print("================")
        print("Commands:")
        print("  python3 replay_data.py list               - List completed rounds")
        print("  python3 replay_data.py list-downloaded    - List downloaded files")
        print("  python3 replay_data.py fetch <id>         - Fetch single round (ground truth only)")
        print("  python3 replay_data.py fetch-all          - Fetch all rounds (ground truth only)")
        print("  python3 replay_data.py fetch-all-replays  - Fetch all rounds WITH full 51-frame replays")
        print("  python3 replay_data.py fetch-replays <id> - Fetch one round with replays")
        print("  python3 replay_data.py retry-missing      - Retry fetching missing replays")
        print("  python3 replay_data.py replay <id> <seed> - Fetch and analyze one replay")
        print("  python3 replay_data.py analyze [file]     - Analyze round data")
        print("  python3 replay_data.py create-dataset     - Create training .npz file")


if __name__ == "__main__":
    main()
