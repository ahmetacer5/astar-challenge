#!/usr/bin/env python3
"""
Test strict mode dialogs.

Dialogs only appear for ACTIVE rounds.
"""

from api_client import confirm_action, get_client, UserCancelledError


def test_dialog():
    """Test the macOS dialog directly."""
    print("Testing macOS dialog...")

    result = confirm_action(
        "Test Dialog",
        "This is a test confirmation dialog.\\n\\nClick Proceed to continue or Cancel to abort.",
        use_gui=True
    )

    if result:
        print("✓ User clicked Proceed")
    else:
        print("✗ User clicked Cancel")


def test_active_round_check():
    """Test that dialogs only show for active rounds."""
    client = get_client(strict=True)

    rounds = client.get_rounds()
    active = [r for r in rounds if r["status"] == "active"]
    completed = [r for r in rounds if r["status"] == "completed"]

    print("\nTesting _is_round_active:")
    if active:
        r = active[0]
        is_active = client._is_round_active(r["id"])
        print(f"  Active round #{r['round_number']}: {is_active} (should be True)")

    if completed:
        r = completed[0]
        is_active = client._is_round_active(r["id"])
        print(f"  Completed round #{r['round_number']}: {is_active} (should be False)")

    print(f"  Fake round ID: {client._is_round_active('fake-id')} (should be False)")


def test_strict_simulate():
    """Test strict mode on simulate (requires token)."""
    import os

    token = os.environ.get("AINM_TOKEN")
    if not token:
        print("\n⚠️  No AINM_TOKEN - skipping simulate test")
        return

    client = get_client(token, strict=True)

    # Get active round
    active = client.get_active_round()
    if not active:
        print("\n⚠️  No active round")
        return

    print(f"\nTesting strict simulate on ACTIVE round #{active['round_number']}...")
    print("  (Dialog should appear)")

    try:
        result = client.simulate(active["id"], seed_index=0, viewport_x=0, viewport_y=0)
        print(f"✓ Simulation completed: {result['queries_used']}/{result['queries_max']} queries used")
    except UserCancelledError:
        print("✗ User cancelled simulation")


def test_completed_round_no_dialog():
    """Test that completed rounds don't show dialog."""
    import os

    token = os.environ.get("AINM_TOKEN")
    if not token:
        print("\n⚠️  No AINM_TOKEN - skipping completed round test")
        return

    client = get_client(token, strict=True)

    rounds = client.get_rounds()
    completed = [r for r in rounds if r["status"] == "completed"]

    if not completed:
        print("\n⚠️  No completed rounds")
        return

    r = completed[0]
    print(f"\nTesting simulate on COMPLETED round #{r['round_number']}...")
    print("  (No dialog should appear - will fail with API error)")

    try:
        # This will fail because round is not active, but NO dialog should appear
        client.simulate(r["id"], seed_index=0)
        print("✓ Unexpectedly succeeded")
    except UserCancelledError:
        print("✗ Dialog appeared (should not have)")
    except Exception as e:
        print(f"✓ No dialog shown, got expected API error: {type(e).__name__}")


if __name__ == "__main__":
    print("=" * 50)
    print("STRICT MODE DIALOG TEST")
    print("=" * 50)
    print("Dialogs only appear for ACTIVE rounds")

    test_dialog()
    test_active_round_check()
    test_completed_round_no_dialog()
    test_strict_simulate()
