#!/usr/bin/env python3
"""
Quick API Test Script

Tests API connectivity and demonstrates logging.
Does NOT submit any predictions.
"""

import os
from api_client import AstarIslandClient, logger, APIError


def test_public_endpoints(client: AstarIslandClient):
    """Test public endpoints that don't require team membership."""
    print("Testing public endpoints...\n")

    # Test /rounds
    print("1. GET /astar-island/rounds")
    try:
        rounds = client.get_rounds()
        print(f"   ✓ Found {len(rounds)} rounds")
        for r in rounds:
            print(f"     - Round #{r.get('round_number')}: {r.get('status')}")
    except Exception as e:
        print(f"   ✗ Error: {e}")

    # Test /leaderboard
    print("\n2. GET /astar-island/leaderboard")
    try:
        lb = client.get_leaderboard()
        print(f"   ✓ Found {len(lb)} teams")
        if lb:
            top = lb[0]
            print(f"     Top team: {top.get('team_name')} ({top.get('weighted_score'):.2f})")
    except Exception as e:
        print(f"   ✗ Error: {e}")

    # Test round details if we have rounds
    if rounds:
        round_id = rounds[0]["id"]
        print(f"\n3. GET /astar-island/rounds/{round_id[:8]}...")
        try:
            details = client.get_round_details(round_id)
            print(f"   ✓ Map: {details.get('map_width')}×{details.get('map_height')}")
            print(f"   ✓ Seeds: {details.get('seeds_count')}")
            states = details.get('initial_states', [])
            print(f"   ✓ Initial states: {len(states)}")
        except Exception as e:
            print(f"   ✗ Error: {e}")


def test_team_endpoints(client: AstarIslandClient):
    """Test team-authenticated endpoints."""
    print("\nTesting team endpoints...\n")

    # Test budget
    print("4. GET /astar-island/budget")
    try:
        budget = client.get_budget()
        print(f"   ✓ Queries: {budget['queries_used']}/{budget['queries_max']}")
    except APIError as e:
        if e.status_code == 403:
            print("   ⚠ Not on a team (403)")
        else:
            print(f"   ✗ Error: {e}")
    except Exception as e:
        print(f"   ✗ Error: {e}")

    # Test my-rounds
    print("\n5. GET /astar-island/my-rounds")
    try:
        my_rounds = client.get_my_rounds()
        print(f"   ✓ Your rounds: {len(my_rounds)}")
    except APIError as e:
        if e.status_code == 403:
            print("   ⚠ Not on a team (403)")
        else:
            print(f"   ✗ Error: {e}")
    except Exception as e:
        print(f"   ✗ Error: {e}")


def print_api_log():
    """Print all logged API calls."""
    print("\n" + "=" * 60)
    print("API CALL LOG")
    print("=" * 60)

    for call in logger.calls:
        status_icon = "✓" if call.response_status < 400 else "✗"
        print(f"\n{status_icon} {call.method} {call.endpoint}")
        print(f"  Status: {call.response_status}")

        if call.request_payload:
            print(f"  Request: {call.request_payload}")

        if call.error:
            print(f"  Error: {call.error}")
        elif call.response_body:
            body_str = str(call.response_body)
            if len(body_str) > 200:
                body_str = body_str[:200] + "..."
            print(f"  Response: {body_str}")


def main():
    token = os.environ.get("AINM_TOKEN")

    if not token:
        print("=" * 60)
        print("API TEST - NO TOKEN")
        print("=" * 60)
        print("\nNo AINM_TOKEN set. Testing with unauthenticated requests.")
        print("Some endpoints may fail.\n")
        print("To set token: export AINM_TOKEN='your-jwt-token'")
        print("Get token from browser cookies at app.ainm.no")
        print("=" * 60)
    else:
        print("=" * 60)
        print("API TEST - AUTHENTICATED")
        print("=" * 60)
        print(f"Token: {token[:20]}...")

    client = AstarIslandClient(token)

    test_public_endpoints(client)
    test_team_endpoints(client)

    print_api_log()

    # Save log to file
    logger.save_to_file("test_api_log.json")
    print(f"\n✓ Full API log saved to test_api_log.json")


if __name__ == "__main__":
    main()
