#!/usr/bin/env python3
"""
Astar Island Simulation Mechanics Visualizer

Visual explanations of how the Norse civilization simulator works.
"""

import os

# ANSI colors for terminal
class C:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"

    # Terrain colors
    OCEAN = "\033[94m"      # Blue
    PLAINS = "\033[93m"     # Yellow
    FOREST = "\033[92m"     # Green
    MOUNTAIN = "\033[97m"   # White
    SETTLEMENT = "\033[91m" # Red
    PORT = "\033[95m"       # Magenta
    RUIN = "\033[90m"       # Gray

    # Phase colors
    GROWTH = "\033[92m"
    CONFLICT = "\033[91m"
    TRADE = "\033[93m"
    WINTER = "\033[96m"
    ENVIRON = "\033[32m"


def clear_screen():
    os.system('clear' if os.name != 'nt' else 'cls')


def print_header(title: str):
    print(f"\n{C.BOLD}{'═' * 60}")
    print(f"  {title}")
    print(f"{'═' * 60}{C.RESET}\n")


def print_section(title: str):
    print(f"\n{C.BOLD}{C.DIM}── {title} ──{C.RESET}\n")


def visualize_terrain_types():
    """Show all terrain types with colors and class mappings."""
    print_header("TERRAIN TYPES & PREDICTION CLASSES")

    terrains = [
        (10, "Ocean",      C.OCEAN,      "~", 0, "Static - Map border, impassable"),
        (11, "Plains",     C.PLAINS,     ".", 0, "Static - Flat buildable land"),
        (0,  "Empty",      C.RESET,      " ", 0, "Static - Generic empty"),
        (4,  "Forest",     C.FOREST,     "F", 4, "Mostly static - Food source, can reclaim ruins"),
        (5,  "Mountain",   C.MOUNTAIN,   "M", 5, "Static - Never changes, impassable"),
        (1,  "Settlement", C.SETTLEMENT, "S", 1, "DYNAMIC - Active Norse village"),
        (2,  "Port",       C.PORT,       "P", 2, "DYNAMIC - Coastal settlement with harbor"),
        (3,  "Ruin",       C.RUIN,       "R", 3, "DYNAMIC - Collapsed settlement"),
    ]

    print(f"  {'Code':<6} {'Terrain':<12} {'Char':<6} {'Class':<7} {'Behavior'}")
    print(f"  {'-'*6} {'-'*12} {'-'*6} {'-'*7} {'-'*35}")

    for code, name, color, char, cls, desc in terrains:
        dynamic = "→" if cls in (1, 2, 3) else " "
        print(f"  {code:<6} {color}{name:<12}{C.RESET} {color}[{char}]{C.RESET}    {cls:<7} {dynamic} {desc}")

    print(f"\n  {C.BOLD}Class 0{C.RESET} = Ocean + Plains + Empty (non-interesting terrain)")
    print(f"  {C.BOLD}Classes 1-3{C.RESET} = Dynamic cells (where predictions matter!)")
    print(f"  {C.BOLD}Classes 4-5{C.RESET} = Mostly/fully static natural features")


def visualize_map_example():
    """Show example map with terrain."""
    print_header("EXAMPLE MAP (10x10 section)")

    # Example terrain grid
    example = [
        "~~~~~~~~~~",
        "~..FF..M.~",
        "~.S..F.M.~",
        "~..P~....~",
        "~.S.~..F.~",
        "~...~....~",
        "~.R.....S~",
        "~..FF....~",
        "~........~",
        "~~~~~~~~~~",
    ]

    char_to_color = {
        '~': C.OCEAN,
        '.': C.PLAINS,
        'F': C.FOREST,
        'M': C.MOUNTAIN,
        'S': C.SETTLEMENT,
        'P': C.PORT,
        'R': C.RUIN,
    }

    print("  ", end="")
    for i in range(10):
        print(f"{i}", end="")
    print("   Legend:")

    legends = [
        f"{C.OCEAN}~{C.RESET} Ocean",
        f"{C.PLAINS}.{C.RESET} Plains",
        f"{C.FOREST}F{C.RESET} Forest",
        f"{C.MOUNTAIN}M{C.RESET} Mountain",
        f"{C.SETTLEMENT}S{C.RESET} Settlement",
        f"{C.PORT}P{C.RESET} Port",
        f"{C.RUIN}R{C.RESET} Ruin",
    ]

    for y, row in enumerate(example):
        print(f"{y} ", end="")
        for char in row:
            color = char_to_color.get(char, C.RESET)
            print(f"{color}{char}{C.RESET}", end="")
        if y < len(legends):
            print(f"   {legends[y]}", end="")
        print()


def visualize_simulation_phases():
    """Show the 5 simulation phases."""
    print_header("SIMULATION PHASES (50 Years)")

    phases = [
        ("1. GROWTH", C.GROWTH, [
            "Settlements produce food from adjacent terrain",
            "Population grows when food is plentiful",
            "Coastal settlements develop PORTS",
            "Build LONGSHIPS for naval operations",
            "Prosperous settlements FOUND new settlements nearby",
        ]),
        ("2. CONFLICT", C.CONFLICT, [
            "Settlements RAID each other",
            "Longships extend raiding range significantly",
            "Low-food settlements raid MORE aggressively",
            "Successful raids: loot resources, damage defender",
            "Conquered settlements may CHANGE FACTION",
        ]),
        ("3. TRADE", C.TRADE, [
            "Ports within range trade (if not at war)",
            "Trade generates WEALTH and FOOD",
            "Technology DIFFUSES between partners",
        ]),
        ("4. WINTER", C.WINTER, [
            "All settlements LOSE FOOD",
            "Severity varies (hidden parameter)",
            "Starvation → Settlement COLLAPSES → RUIN",
            "Population disperses to nearby friendly settlements",
        ]),
        ("5. ENVIRONMENT", C.ENVIRON, [
            "Nature reclaims abandoned land",
            "Nearby settlements may REBUILD ruins",
            "New outposts inherit patron's resources",
            "Unclaimed ruins → FOREST or PLAINS",
        ]),
    ]

    print("  ┌─────────────────────────────────────────────────────────┐")
    print("  │  YEAR CYCLE (repeats 50 times)                         │")
    print("  │                                                         │")

    for name, color, details in phases:
        print(f"  │  {color}{C.BOLD}{name}{C.RESET}")
        for detail in details:
            print(f"  │    • {detail}")
        print("  │      ↓")

    print("  │  (next year)")
    print("  └─────────────────────────────────────────────────────────┘")


def visualize_settlement_lifecycle():
    """Show how settlements evolve."""
    print_header("SETTLEMENT LIFECYCLE")

    print(f"""
  {C.PLAINS}Plains{C.RESET} ──────────────────────────────────────────────────────────
       │
       │ (founding by nearby prosperous settlement)
       ▼
  {C.SETTLEMENT}┌─────────────┐{C.RESET}
  {C.SETTLEMENT}│ SETTLEMENT  │{C.RESET} ◄── Tracks: population, food, wealth, defense,
  {C.SETTLEMENT}│     [S]     │{C.RESET}              tech level, faction (owner_id)
  {C.SETTLEMENT}└─────────────┘{C.RESET}
       │
       ├──────────────────────┬────────────────────────┐
       │                      │                        │
       │ (on coast)           │ (raided/starved/       │ (conquered)
       │                      │  harsh winter)         │
       ▼                      ▼                        ▼
  {C.PORT}┌─────────────┐{C.RESET}      {C.RUIN}┌─────────────┐{C.RESET}      {C.SETTLEMENT}┌─────────────┐{C.RESET}
  {C.PORT}│    PORT     │{C.RESET}      {C.RUIN}│    RUIN     │{C.RESET}      {C.SETTLEMENT}│ SETTLEMENT  │{C.RESET}
  {C.PORT}│     [P]     │{C.RESET}      {C.RUIN}│     [R]     │{C.RESET}      {C.SETTLEMENT}│  (new owner)│{C.RESET}
  {C.PORT}└─────────────┘{C.RESET}      {C.RUIN}└─────────────┘{C.RESET}      {C.SETTLEMENT}└─────────────┘{C.RESET}
       │                      │
       │ (can also collapse)  ├─────────────────────────┐
       │         │            │                         │
       ▼         ▼            │ (rebuilt by neighbor)   │ (nature reclaims)
      {C.RUIN}RUIN{C.RESET}     {C.RUIN}RUIN{C.RESET}          ▼                         ▼
                         {C.SETTLEMENT}SETTLEMENT{C.RESET} or {C.PORT}PORT{C.RESET}      {C.FOREST}FOREST{C.RESET} or {C.PLAINS}PLAINS{C.RESET}
""")


def visualize_settlement_stats():
    """Show settlement internal properties."""
    print_header("SETTLEMENT PROPERTIES")

    print(f"""
  ┌─────────────────────────────────────────────────────────────────┐
  │                      SETTLEMENT DATA                            │
  ├─────────────────────────────────────────────────────────────────┤
  │                                                                 │
  │  {C.BOLD}VISIBLE in initial state:{C.RESET}                                     │
  │    • Position (x, y)                                            │
  │    • has_port (boolean)                                         │
  │    • alive (boolean)                                            │
  │                                                                 │
  │  {C.BOLD}HIDDEN until simulation query:{C.RESET}                                │
  │    • population  ─── Affects growth, defense, founding          │
  │    • food        ─── Low food = aggressive raiding, collapse    │
  │    • wealth      ─── Trading benefits                           │
  │    • defense     ─── Raid resistance                            │
  │    • tech_level  ─── Spreads through trade                      │
  │    • owner_id    ─── Faction allegiance                         │
  │    • has_longship ── Extends raiding/trading range              │
  │                                                                 │
  └─────────────────────────────────────────────────────────────────┘
""")


def visualize_viewport_constraint():
    """Show the viewport observation constraint."""
    print_header("VIEWPORT CONSTRAINT")

    print(f"""
  {C.BOLD}The Challenge:{C.RESET} Predict 40×40 map with only 50 queries of 15×15 viewport

  ┌────────────────────────────────────────┐
  │ {C.DIM}40×40 FULL MAP (1,600 cells){C.RESET}           │
  │                                        │
  │    {C.DIM}You cannot see this...{C.RESET}              │
  │         ┌───────────────┐              │
  │         │{C.BOLD}15×15 VIEWPORT{C.RESET} │◄─── Each query  │
  │         │{C.BOLD} (225 cells)   {C.RESET}│     reveals     │
  │         │               │     only this │
  │         │   {C.SETTLEMENT}S{C.RESET} {C.PORT}P{C.RESET} {C.FOREST}F{C.RESET}     │               │
  │         │     {C.RUIN}R{C.RESET}   {C.SETTLEMENT}S{C.RESET}   │               │
  │         └───────────────┘              │
  │                                        │
  │    {C.DIM}...or this{C.RESET}                          │
  │                                        │
  └────────────────────────────────────────┘

  {C.BOLD}Budget:{C.RESET} 50 queries total across 5 seeds

  Coverage math:
    • 50 queries × 225 cells = 11,250 cell observations
    • But: 5 seeds × 1,600 cells = 8,000 cells to predict
    • {C.BOLD}Stochastic:{C.RESET} Same viewport gives DIFFERENT results each query!

  {C.BOLD}Strategy:{C.RESET} Must learn hidden rules to predict unobserved areas
""")


def visualize_stochastic_nature():
    """Show how stochastic simulation works."""
    print_header("STOCHASTIC SIMULATION")

    print(f"""
  {C.BOLD}Same initial state + Same parameters = DIFFERENT outcomes{C.RESET}

  Initial State (Seed 0):          Query 1 Result:        Query 2 Result:
  ┌─────────────────┐              ┌─────────────────┐    ┌─────────────────┐
  │ {C.PLAINS}. . .{C.RESET} {C.FOREST}F F{C.RESET} {C.PLAINS}. .{C.RESET} │              │ {C.PLAINS}. .{C.RESET} {C.SETTLEMENT}S{C.RESET} {C.FOREST}F F{C.RESET} {C.PLAINS}. .{C.RESET} │    │ {C.PLAINS}. . .{C.RESET} {C.FOREST}F{C.RESET} {C.RUIN}R{C.RESET} {C.PLAINS}. .{C.RESET} │
  │ {C.PLAINS}. .{C.RESET} {C.SETTLEMENT}S{C.RESET} {C.PLAINS}. . . .{C.RESET} │     ──►      │ {C.PLAINS}. .{C.RESET} {C.PORT}P{C.RESET} {C.PLAINS}. . . .{C.RESET} │    │ {C.PLAINS}. .{C.RESET} {C.SETTLEMENT}S{C.RESET} {C.PLAINS}. .{C.RESET} {C.SETTLEMENT}S{C.RESET} {C.PLAINS}.{C.RESET} │
  │ {C.PLAINS}. . . .{C.RESET} {C.SETTLEMENT}S{C.RESET} {C.PLAINS}. .{C.RESET} │    50 yrs    │ {C.PLAINS}. .{C.RESET} {C.RUIN}R{C.RESET} {C.PLAINS}. .{C.RESET} {C.SETTLEMENT}S{C.RESET} {C.PLAINS}.{C.RESET} │    │ {C.PLAINS}. . .{C.RESET} {C.PORT}P{C.RESET} {C.PLAINS}. . .{C.RESET} │
  └─────────────────┘              └─────────────────┘    └─────────────────┘
                                   (sim_seed: 12345)      (sim_seed: 67890)

  {C.BOLD}This is why you predict PROBABILITIES, not exact outcomes!{C.RESET}

  Example prediction for a cell:
  ┌────────────────────────────────────────────────────────────┐
  │ Cell (5, 3) prediction: [0.10, 0.45, 0.25, 0.15, 0.05, 0.0]│
  │                          │     │     │     │     │     │  │
  │                       Empty  Settl  Port  Ruin Forest Mtn │
  │                                                            │
  │ Meaning: 45% Settlement, 25% Port, 15% Ruin, 10% Empty...  │
  └────────────────────────────────────────────────────────────┘
""")


def visualize_prediction_format():
    """Show prediction tensor format."""
    print_header("PREDICTION FORMAT")

    print(f"""
  Submit: {C.BOLD}H × W × 6{C.RESET} probability tensor for each seed

  prediction[y][x] = [p_empty, p_settlement, p_port, p_ruin, p_forest, p_mountain]
                      │        │             │       │       │         │
                      │        │             │       │       │         └─ Class 5
                      │        │             │       │       └─────────── Class 4
                      │        │             │       └─────────────────── Class 3
                      │        │             └─────────────────────────── Class 2
                      │        └───────────────────────────────────────── Class 1
                      └────────────────────────────────────────────────── Class 0

  {C.BOLD}Rules:{C.RESET}
    • All 6 values must sum to 1.0 (±0.01 tolerance)
    • All values must be ≥ 0

  {C.BOLD}⚠️  CRITICAL: Never use 0.0!{C.RESET}
    • If ground truth has p > 0 but you predict 0, KL divergence = ∞
    • Always use minimum floor: {C.BOLD}0.01{C.RESET}

  Example safe prediction:
  ```python
  prediction = model.predict(...)
  prediction = np.maximum(prediction, 0.01)  # Floor
  prediction = prediction / prediction.sum(axis=-1, keepdims=True)  # Renormalize
  ```
""")


def visualize_scoring():
    """Show scoring mechanism."""
    print_header("SCORING: ENTROPY-WEIGHTED KL DIVERGENCE")

    print(f"""
  {C.BOLD}Ground Truth:{C.RESET} Computed from hundreds of Monte Carlo simulations

  {C.BOLD}KL Divergence{C.RESET} (per cell):
    KL(p || q) = Σ pᵢ × log(pᵢ / qᵢ)

    where p = ground truth, q = your prediction
    Lower KL = better match

  {C.BOLD}Entropy Weighting:{C.RESET}
    • Static cells (ocean stays ocean) have LOW entropy → excluded
    • Dynamic cells (might be Settlement OR Ruin) have HIGH entropy → weighted more

    entropy(cell) = -Σ pᵢ × log(pᵢ)

  {C.BOLD}Final Score:{C.RESET}
  ┌─────────────────────────────────────────────────────────────────┐
  │                                                                 │
  │  weighted_kl = Σ entropy(cell) × KL(truth, pred)                │
  │                ─────────────────────────────────                │
  │                       Σ entropy(cell)                           │
  │                                                                 │
  │  score = 100 × exp(-3 × weighted_kl)                            │
  │                                                                 │
  │  {C.BOLD}100{C.RESET} = perfect    {C.BOLD}~50{C.RESET} = decent    {C.BOLD}~1-5{C.RESET} = uniform baseline     │
  │                                                                 │
  └─────────────────────────────────────────────────────────────────┘
""")


def visualize_strategy():
    """Show strategic considerations."""
    print_header("STRATEGY INSIGHTS")

    print(f"""
  {C.BOLD}1. STATIC CELLS ARE FREE POINTS{C.RESET}
     • Mountains NEVER change → predict [0.01, 0.01, 0.01, 0.01, 0.01, 0.95]
     • Ocean NEVER changes → predict [0.95, 0.01, 0.01, 0.01, 0.01, 0.01]
     • These cells have ~0 entropy, barely affect score

  {C.BOLD}2. FOCUS ON DYNAMIC REGIONS{C.RESET}
     • Areas around initial settlements = high entropy
     • Coastlines (ports can form) = important
     • Plains near settlements (expansion) = important

  {C.BOLD}3. LEARN HIDDEN PARAMETERS{C.RESET}
     • Winter severity: How often do settlements collapse?
     • Expansion rate: How far do settlements spread?
     • Raid intensity: How much faction change?
     • Forest reclamation: Do ruins become forest or get rebuilt?

  {C.BOLD}4. QUERY BUDGET STRATEGY{C.RESET}
     • 50 queries / 5 seeds = ~10 per seed
     • Option A: Even split (10 per seed)
     • Option B: Focus on "interesting" seeds
     • Multiple queries on same viewport → estimate probability distribution!

  {C.BOLD}5. EXTRAPOLATION{C.RESET}
     • You can't observe everything
     • Use patterns from observed areas to predict unobserved
     • Initial state + learned rules → full map prediction
""")


def run_all_visualizations():
    """Run all visualizations in sequence."""
    visualizations = [
        ("Terrain Types", visualize_terrain_types),
        ("Example Map", visualize_map_example),
        ("Simulation Phases", visualize_simulation_phases),
        ("Settlement Lifecycle", visualize_settlement_lifecycle),
        ("Settlement Properties", visualize_settlement_stats),
        ("Viewport Constraint", visualize_viewport_constraint),
        ("Stochastic Nature", visualize_stochastic_nature),
        ("Prediction Format", visualize_prediction_format),
        ("Scoring", visualize_scoring),
        ("Strategy", visualize_strategy),
    ]

    print(f"\n{C.BOLD}{'═' * 60}")
    print("  ASTAR ISLAND SIMULATION MECHANICS VISUALIZER")
    print(f"{'═' * 60}{C.RESET}")
    print("\nThis guide explains how the Norse civilization simulator works.\n")

    for i, (name, func) in enumerate(visualizations, 1):
        print(f"  {i:2}. {name}")

    print(f"\n  {len(visualizations) + 1}. Show ALL")
    print("   0. Exit")

    while True:
        try:
            choice = input(f"\nSelect visualization (0-{len(visualizations) + 1}): ").strip()

            if choice == "0":
                break
            elif choice == str(len(visualizations) + 1):
                for name, func in visualizations:
                    func()
                    input(f"\n{C.DIM}Press Enter for next...{C.RESET}")
            elif choice.isdigit() and 1 <= int(choice) <= len(visualizations):
                visualizations[int(choice) - 1][1]()
            else:
                print("Invalid choice")
        except (EOFError, KeyboardInterrupt):
            break

    print("\n✓ Done")


if __name__ == "__main__":
    run_all_visualizations()
