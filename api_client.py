"""
Astar Island API Client

Provides typed functions for all Astar Island endpoints with request/response logging.
Each API call stores: endpoint path, request payload, and response.
"""

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
import requests


BASE_URL = "https://api.ainm.no"


# ==================== USER CONFIRMATION ====================

def _macos_dialog(title: str, message: str, buttons: list[str] = ["Cancel", "OK"]) -> str:
    """
    Show macOS native dialog using osascript.
    Returns the button text that was clicked.
    """
    buttons_str = ", ".join(f'"{b}"' for b in buttons)
    script = f'''
    display dialog "{message}" with title "{title}" buttons {{{buttons_str}}} default button "{buttons[-1]}"
    '''
    try:
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=60
        )
        if result.returncode == 0:
            # Parse "button returned:OK" format
            output = result.stdout.strip()
            if "button returned:" in output:
                return output.split("button returned:")[-1].strip()
            return buttons[-1]  # Default to last button
        else:
            return buttons[0]  # User cancelled
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return buttons[0]


def _terminal_confirm(prompt: str) -> bool:
    """Fallback terminal confirmation."""
    try:
        response = input(f"\n⚠️  {prompt} [y/N]: ").strip().lower()
        return response in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        return False


def confirm_action(title: str, message: str, use_gui: bool = True) -> bool:
    """
    Ask user for confirmation before proceeding.

    Args:
        title: Dialog title
        message: Confirmation message
        use_gui: Use macOS GUI dialog (falls back to terminal if unavailable)

    Returns:
        True if user confirmed, False otherwise
    """
    if use_gui and sys.platform == "darwin":
        result = _macos_dialog(title, message, ["Cancel", "Proceed"])
        return result == "Proceed"
    else:
        return _terminal_confirm(message)


@dataclass
class APICallRecord:
    """Record of a single API call."""
    timestamp: str
    method: str
    endpoint: str
    request_payload: Optional[dict]
    response_status: int
    response_body: dict | list | None
    error: Optional[str] = None


@dataclass
class APILogger:
    """Stores all API call records."""
    calls: list[APICallRecord] = field(default_factory=list)

    def log(self, method: str, endpoint: str, payload: Optional[dict],
            status: int, body: dict | list | None, error: Optional[str] = None) -> APICallRecord:
        record = APICallRecord(
            timestamp=datetime.utcnow().isoformat() + "Z",
            method=method,
            endpoint=endpoint,
            request_payload=payload,
            response_status=status,
            response_body=body,
            error=error
        )
        self.calls.append(record)
        return record

    def get_calls_by_endpoint(self, endpoint: str) -> list[APICallRecord]:
        return [c for c in self.calls if c.endpoint == endpoint]

    def save_to_file(self, path: str):
        data = [
            {
                "timestamp": c.timestamp,
                "method": c.method,
                "endpoint": c.endpoint,
                "request_payload": c.request_payload,
                "response_status": c.response_status,
                "response_body": c.response_body,
                "error": c.error
            }
            for c in self.calls
        ]
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def print_summary(self):
        print(f"\n=== API Call Summary ({len(self.calls)} calls) ===")
        for c in self.calls:
            status_str = f"[{c.response_status}]" if c.response_status else "[ERR]"
            print(f"{c.timestamp} {c.method} {c.endpoint} {status_str}")


# Global logger instance
logger = APILogger()


class AstarIslandClient:
    """Client for Astar Island API endpoints."""

    # Terrain type codes
    TERRAIN = {
        0: "Empty",
        1: "Settlement",
        2: "Port",
        3: "Ruin",
        4: "Forest",
        5: "Mountain",
        10: "Ocean",
        11: "Plains"
    }

    # Prediction class indices
    CLASS_EMPTY = 0       # Ocean, Plains, Empty
    CLASS_SETTLEMENT = 1
    CLASS_PORT = 2
    CLASS_RUIN = 3
    CLASS_FOREST = 4
    CLASS_MOUNTAIN = 5

    def __init__(self, token: Optional[str] = None, strict: bool = False, use_gui: bool = True):
        """
        Initialize client with JWT token.

        Args:
            token: JWT token (or set AINM_TOKEN env var)
            strict: If True, require user confirmation before simulate/submit
            use_gui: If True, use macOS native dialogs for confirmation
        """
        self.session = requests.Session()
        self.token = token or os.environ.get("AINM_TOKEN")
        self.strict = strict
        self.use_gui = use_gui

        if self.token:
            self.session.headers["Authorization"] = f"Bearer {self.token}"

    def _request(self, method: str, endpoint: str, payload: Optional[dict] = None) -> dict | list | None:
        """Make authenticated request and log it."""
        url = f"{BASE_URL}{endpoint}"

        try:
            if method == "GET":
                resp = self.session.get(url)
            elif method == "POST":
                resp = self.session.post(url, json=payload)
            else:
                raise ValueError(f"Unsupported method: {method}")

            try:
                body = resp.json()
            except:
                body = None

            error = None
            if resp.status_code >= 400:
                error = f"HTTP {resp.status_code}: {resp.text[:200]}"

            logger.log(method, endpoint, payload, resp.status_code, body, error)

            if resp.status_code >= 400:
                raise APIError(resp.status_code, body, endpoint)

            return body

        except requests.RequestException as e:
            logger.log(method, endpoint, payload, 0, None, str(e))
            raise

    # ==================== PUBLIC ENDPOINTS ====================

    def get_rounds(self) -> list[dict]:
        """
        GET /astar-island/rounds

        List all rounds with status and timing.

        Returns:
            List of rounds with: id, round_number, event_date, status,
            map_width, map_height, prediction_window_minutes, started_at,
            closes_at, round_weight, created_at

        Round status: pending | active | scoring | completed
        """
        return self._request("GET", "/astar-island/rounds")

    def get_round_details(self, round_id: str) -> dict:
        """
        GET /astar-island/rounds/{round_id}

        Get round details including initial map states for all seeds.

        Args:
            round_id: UUID of the round

        Returns:
            Round details with:
            - id, round_number, status, map_width, map_height
            - seeds_count: Number of seeds (typically 5)
            - initial_states: List of {grid, settlements} per seed
              - grid: 2D array of terrain codes
              - settlements: List of {x, y, has_port, alive}

        Grid cell values:
            0=Empty, 1=Settlement, 2=Port, 3=Ruin, 4=Forest, 5=Mountain,
            10=Ocean, 11=Plains
        """
        return self._request("GET", f"/astar-island/rounds/{round_id}")

    def get_leaderboard(self) -> list[dict]:
        """
        GET /astar-island/leaderboard

        Public leaderboard. Each team's score is their best round score.

        Returns:
            List of teams with: team_id, team_name, team_slug,
            weighted_score, rounds_participated, hot_streak_score,
            rank, is_verified
        """
        return self._request("GET", "/astar-island/leaderboard")

    # ==================== TEAM ENDPOINTS ====================

    def get_budget(self) -> dict:
        """
        GET /astar-island/budget

        Check team's remaining query budget for the active round.

        Returns:
            {round_id, queries_used, queries_max, active}

        Raises:
            APIError(403): Not on a team
        """
        return self._request("GET", "/astar-island/budget")

    def _is_round_active(self, round_id: str) -> bool:
        """Check if a round is currently active."""
        try:
            rounds = self._request("GET", "/astar-island/rounds")
            for r in rounds:
                if r.get("id") == round_id:
                    return r.get("status") == "active"
            return False
        except:
            return False  # Assume not active on error

    def simulate(self, round_id: str, seed_index: int,
                 viewport_x: int = 0, viewport_y: int = 0,
                 viewport_w: int = 15, viewport_h: int = 15,
                 bypass_strict: bool = False) -> dict:
        """
        POST /astar-island/simulate

        Run one stochastic simulation and observe through viewport.
        Costs 1 query from budget (50 per round).

        Args:
            round_id: UUID of active round
            seed_index: Which seed to simulate (0-4)
            viewport_x: Left edge of viewport (default 0)
            viewport_y: Top edge of viewport (default 0)
            viewport_w: Viewport width 5-15 (default 15)
            viewport_h: Viewport height 5-15 (default 15)
            bypass_strict: Skip confirmation even in strict mode

        Returns:
            {
                grid: 2D viewport region after simulation,
                settlements: List of settlements in viewport with full stats
                    (x, y, population, food, wealth, defense, has_port, alive, owner_id),
                viewport: {x, y, w, h} actual bounds,
                width: Full map width,
                height: Full map height,
                queries_used, queries_max
            }

        Rate limit: 5 req/sec per team

        Raises:
            APIError(400): Round not active or invalid seed_index
            APIError(403): Not on a team
            APIError(404): Round not found
            APIError(429): Budget exhausted or rate limit exceeded
            UserCancelledError: User declined in strict mode
        """
        # Strict mode confirmation - only for active rounds
        if self.strict and not bypass_strict and self._is_round_active(round_id):
            message = (
                f"Run simulation on ACTIVE round?\\n\\n"
                f"Seed: {seed_index}\\n"
                f"Viewport: ({viewport_x},{viewport_y}) {viewport_w}×{viewport_h}\\n\\n"
                f"This will use 1 query from your budget."
            )
            if not confirm_action("Confirm Simulation", message, self.use_gui):
                raise UserCancelledError("Simulation cancelled by user")

        payload = {
            "round_id": round_id,
            "seed_index": seed_index,
            "viewport_x": viewport_x,
            "viewport_y": viewport_y,
            "viewport_w": viewport_w,
            "viewport_h": viewport_h
        }
        return self._request("POST", "/astar-island/simulate", payload)

    def submit(self, round_id: str, seed_index: int, prediction: list,
               bypass_strict: bool = False) -> dict:
        """
        POST /astar-island/submit

        Submit prediction for one seed. Resubmitting overwrites previous.

        !! WARNING: This submits to the live competition !!

        Args:
            round_id: UUID of active round
            seed_index: Which seed this prediction is for (0-4)
            prediction: H×W×6 tensor - probability per cell per class
                prediction[y][x][class] where class is:
                0=Empty, 1=Settlement, 2=Port, 3=Ruin, 4=Forest, 5=Mountain
                Each cell's 6 probabilities must sum to 1.0 (±0.01)
            bypass_strict: Skip confirmation even in strict mode

        Returns:
            {status: "accepted", round_id, seed_index}

        Rate limit: 2 req/sec per team

        Raises:
            APIError(400): Validation error (wrong dimensions, probs don't sum to 1)
            APIError(403): Not on a team
            APIError(404): Round not found
            APIError(429): Rate limit exceeded
            UserCancelledError: User declined in strict mode
        """
        # Strict mode confirmation - only for active rounds
        if self.strict and not bypass_strict and self._is_round_active(round_id):
            # Get prediction dimensions for display
            h = len(prediction) if prediction else 0
            w = len(prediction[0]) if prediction and prediction[0] else 0

            message = (
                f"⚠️ SUBMIT TO ACTIVE ROUND?\\n\\n"
                f"Round ID: {round_id[:8]}...\\n"
                f"Seed: {seed_index}\\n"
                f"Prediction size: {h}×{w}×6\\n\\n"
                f"This submits to the LIVE competition!"
            )
            if not confirm_action("⚠️ Confirm Submission", message, self.use_gui):
                raise UserCancelledError("Submission cancelled by user")

        payload = {
            "round_id": round_id,
            "seed_index": seed_index,
            "prediction": prediction
        }
        return self._request("POST", "/astar-island/submit", payload)

    def get_my_rounds(self) -> list[dict]:
        """
        GET /astar-island/my-rounds

        Get all rounds with team's scores, rank, and budget.

        Returns:
            List of rounds with standard fields plus:
            - round_score: Average score across seeds (null if not scored)
            - seed_scores: Per-seed scores (null if not scored)
            - seeds_submitted: Number of seeds submitted
            - rank: Team's rank for this round
            - total_teams: Total teams scored
            - queries_used, queries_max
            - initial_grid: Initial terrain grid for first seed

        Raises:
            APIError(403): Not on a team
        """
        return self._request("GET", "/astar-island/my-rounds")

    def get_my_predictions(self, round_id: str) -> list[dict]:
        """
        GET /astar-island/my-predictions/{round_id}

        Get team's submitted predictions with derived visualizations.

        Args:
            round_id: UUID of the round

        Returns:
            List per seed with:
            - seed_index: Which seed (0-4)
            - argmax_grid: H×W predicted class indices
            - confidence_grid: H×W confidence values (max prob per cell)
            - score: Score for this seed (null if not scored)
            - submitted_at: ISO timestamp

        Raises:
            APIError(403): Not on a team
        """
        return self._request("GET", f"/astar-island/my-predictions/{round_id}")

    def get_analysis(self, round_id: str, seed_index: int) -> dict:
        """
        GET /astar-island/analysis/{round_id}/{seed_index}

        Post-round analysis with prediction vs ground truth.
        Only available after round is completed.

        Args:
            round_id: UUID of the round
            seed_index: Which seed (0-4)

        Returns:
            {
                prediction: Your H×W×6 probability tensor,
                ground_truth: Actual H×W×6 distribution,
                score: Your score for this seed,
                width, height: Map dimensions,
                initial_grid: Initial terrain
            }

        Raises:
            APIError(400): Round not completed or invalid seed_index
            APIError(403): Not on a team
            APIError(404): Round not found
        """
        return self._request("GET", f"/astar-island/analysis/{round_id}/{seed_index}")

    def get_replay(self, round_id: str, seed_index: int) -> dict:
        """
        POST /astar-island/replay

        Get full simulation replay with 51 frames (year 0-50).
        Only available for completed rounds.

        Args:
            round_id: UUID of the round
            seed_index: Which seed (0-4)

        Returns:
            {
                round_id: UUID,
                seed_index: int,
                sim_seed: int (the random seed used for this replay),
                width: int,
                height: int,
                frames: [
                    {
                        step: int (0-50),
                        grid: 2D terrain codes,
                        settlements: [
                            {x, y, population, food, wealth, defense,
                             has_port, alive, owner_id}
                        ]
                    },
                    ... (51 frames total)
                ]
            }

        Raises:
            APIError(400): Round not completed or invalid seed_index
            APIError(403): Not on a team
            APIError(404): Round not found
        """
        payload = {
            "round_id": round_id,
            "seed_index": seed_index
        }
        return self._request("POST", "/astar-island/replay", payload)

    # ==================== HELPER METHODS ====================

    def get_active_round(self) -> Optional[dict]:
        """Get the currently active round, or None."""
        rounds = self.get_rounds()
        for r in rounds:
            if r.get("status") == "active":
                return r
        return None

    def terrain_code_to_class(self, code: int) -> int:
        """Convert terrain code to prediction class index."""
        if code in (0, 10, 11):  # Empty, Ocean, Plains
            return self.CLASS_EMPTY
        return code  # 1-5 map directly

    def grid_to_class_grid(self, grid: list[list[int]]) -> list[list[int]]:
        """Convert terrain grid to class index grid."""
        return [[self.terrain_code_to_class(cell) for cell in row] for row in grid]


class APIError(Exception):
    """API error with status code and response body."""

    def __init__(self, status_code: int, body: dict | None, endpoint: str):
        self.status_code = status_code
        self.body = body
        self.endpoint = endpoint
        super().__init__(f"API error {status_code} on {endpoint}: {body}")


class UserCancelledError(Exception):
    """User cancelled the action in strict mode."""
    pass


# ==================== CONVENIENCE FUNCTIONS ====================

def get_client(token: Optional[str] = None, strict: bool = False, use_gui: bool = True) -> AstarIslandClient:
    """
    Create a new client instance.

    Args:
        token: JWT token (or uses AINM_TOKEN env var)
        strict: Require user confirmation before simulate/submit
        use_gui: Use macOS native dialogs (falls back to terminal)
    """
    return AstarIslandClient(token, strict=strict, use_gui=use_gui)


def print_round_info(round_data: dict):
    """Pretty print round information."""
    print(f"Round #{round_data.get('round_number', '?')}")
    print(f"  ID: {round_data.get('id')}")
    print(f"  Status: {round_data.get('status')}")
    print(f"  Map: {round_data.get('map_width')}x{round_data.get('map_height')}")
    if 'seeds_count' in round_data:
        print(f"  Seeds: {round_data['seeds_count']}")
    if 'started_at' in round_data:
        print(f"  Started: {round_data['started_at']}")
    if 'closes_at' in round_data:
        print(f"  Closes: {round_data['closes_at']}")


def print_budget(budget: dict):
    """Pretty print budget information."""
    print(f"Budget: {budget['queries_used']}/{budget['queries_max']} queries used")
    print(f"  Round: {budget.get('round_id', 'N/A')}")
    print(f"  Active: {budget.get('active', False)}")
