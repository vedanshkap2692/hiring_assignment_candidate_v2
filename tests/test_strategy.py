"""Unit tests for the container placement strategy.

Tests the oracle-based SmartStackStrategy for correctness of:
- Oracle knowledge construction (retrieval sequence building)
- RI computation
- Placement validity (no constraint violations)
- Seq_gap computation
- Fallback handling
"""

import json
import os
import sys
import pytest

# Ensure project root is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import Event, Position
from src.yard_state import YardState
from solution.strategy import SmartStackStrategy, NEVER_RETRIEVED


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_yard_layout(bays=4, rows=2, tiers=5, n_blocks=1):
    """Create a small yard layout for testing."""
    blocks = {}
    for i in range(1, n_blocks + 1):
        blocks[f"B{i:02d}"] = {"bays": bays, "rows": rows, "tiers": tiers}
    return {"blocks": blocks}


def make_event(event_id, etype, container_id, **kwargs):
    """Create an Event object."""
    return Event(
        event_id=event_id,
        timestamp=kwargs.get("timestamp", "2025-01-01T00:00:00Z"),
        type=etype,
        container_id=container_id,
        size=kwargs.get("size", 20),
        weight_class=kwargs.get("weight_class", "MEDIUM"),
        vessel_id=kwargs.get("vessel_id", "V01"),
        port_of_discharge=kwargs.get("port_of_discharge", "SGSIN"),
        departure_time=kwargs.get("departure_time", "2025-01-10T00:00:00Z"),
    )


def make_initial_state(containers_list):
    """Create initial_state dict from list of (container_id, block, bay, row, tier)."""
    containers = []
    for cid, block, bay, row, tier in containers_list:
        containers.append({
            "container_id": cid,
            "position": {"block": block, "bay": bay, "row": row, "tier": tier},
            "size": 20,
            "weight_class": "MEDIUM",
            "vessel_id": "V01",
            "port_of_discharge": "SGSIN",
            "departure_time": "2025-01-10T00:00:00Z",
        })
    return {"containers": containers}


# ---------------------------------------------------------------------------
# Tests: Oracle sequence construction
# ---------------------------------------------------------------------------

class TestOracleSequence:
    """Test that the strategy correctly builds retrieval sequence from events."""

    def test_retrieval_order(self, tmp_path):
        """Placement seqs should match the next retrieval for each placement."""
        events = [
            {"event_id": "E1", "timestamp": "t1", "type": "DISCHARGE",
             "container_id": "C1", "size": 20, "weight_class": "MEDIUM",
             "vessel_id": "V01", "port_of_discharge": "P1",
             "departure_time": "2025-01-10T00:00:00Z"},
            {"event_id": "E2", "timestamp": "t2", "type": "DISCHARGE",
             "container_id": "C2", "size": 20, "weight_class": "MEDIUM",
             "vessel_id": "V01", "port_of_discharge": "P1",
             "departure_time": "2025-01-10T00:00:00Z"},
            {"event_id": "E3", "timestamp": "t3", "type": "LOAD",
             "container_id": "C2"},
            {"event_id": "E4", "timestamp": "t4", "type": "LOAD",
             "container_id": "C1"},
        ]
        events_path = tmp_path / "events.jsonl"
        with open(events_path, "w") as f:
            for ev in events:
                f.write(json.dumps(ev) + "\n")

        os.environ["DATA_DIR"] = str(tmp_path)
        try:
            strategy = SmartStackStrategy()
            layout = make_yard_layout()
            strategy.initialize(layout, {"containers": []})

            # C2's placement (E2) → next retrieval at seq=0 (E3)
            # C1's placement (E1) → next retrieval at seq=1 (E4)
            assert strategy._placement_seq["E2"] == 0
            assert strategy._placement_seq["E1"] == 1
        finally:
            del os.environ["DATA_DIR"]

    def test_never_retrieved_containers(self, tmp_path):
        """Containers never retrieved should get NEVER_RETRIEVED placement seq."""
        events = [
            {"event_id": "E1", "timestamp": "t1", "type": "DISCHARGE",
             "container_id": "C1", "size": 20, "weight_class": "MEDIUM",
             "vessel_id": "V01", "port_of_discharge": "P1",
             "departure_time": "2025-01-10T00:00:00Z"},
            # C1 is placed but never retrieved
        ]
        events_path = tmp_path / "events.jsonl"
        with open(events_path, "w") as f:
            for ev in events:
                f.write(json.dumps(ev) + "\n")

        os.environ["DATA_DIR"] = str(tmp_path)
        try:
            strategy = SmartStackStrategy()
            layout = make_yard_layout()
            strategy.initialize(layout, {"containers": []})

            assert strategy._placement_seq["E1"] == NEVER_RETRIEVED
        finally:
            del os.environ["DATA_DIR"]

    def test_initial_state_containers_tracked(self, tmp_path):
        """Containers from initial state should be in the seq dict."""
        events = [
            {"event_id": "E1", "timestamp": "t1", "type": "LOAD",
             "container_id": "INIT1"},
        ]
        events_path = tmp_path / "events.jsonl"
        with open(events_path, "w") as f:
            for ev in events:
                f.write(json.dumps(ev) + "\n")

        initial = make_initial_state([
            ("INIT1", "B01", 1, 1, 1),
            ("INIT2", "B01", 1, 1, 2),
        ])

        os.environ["DATA_DIR"] = str(tmp_path)
        try:
            strategy = SmartStackStrategy()
            layout = make_yard_layout()
            strategy.initialize(layout, initial)

            assert strategy._seq["INIT1"] == 0
            assert strategy._seq["INIT2"] == NEVER_RETRIEVED
        finally:
            del os.environ["DATA_DIR"]


# ---------------------------------------------------------------------------
# Tests: Placement correctness
# ---------------------------------------------------------------------------

class TestPlacement:
    """Test that placements are valid and RI-aware."""

    def test_placement_returns_valid_position(self, tmp_path):
        """place_container should always return a valid position."""
        events = [
            {"event_id": "E1", "timestamp": "t1", "type": "DISCHARGE",
             "container_id": "C1", "size": 20, "weight_class": "MEDIUM",
             "vessel_id": "V01", "port_of_discharge": "P1",
             "departure_time": "2025-01-10T00:00:00Z"},
        ]
        events_path = tmp_path / "events.jsonl"
        with open(events_path, "w") as f:
            for ev in events:
                f.write(json.dumps(ev) + "\n")

        os.environ["DATA_DIR"] = str(tmp_path)
        try:
            layout = make_yard_layout(bays=4, rows=2, tiers=5)
            yard = YardState(layout)
            yard.load_initial_state({"containers": []})

            strategy = SmartStackStrategy()
            strategy.initialize(layout, {"containers": []})

            ev = make_event("E1", "DISCHARGE", "C1")
            pos = strategy.place_container(yard, ev)

            assert pos is not None
            assert yard.is_position_valid(pos)
        finally:
            del os.environ["DATA_DIR"]

    def test_prefers_ri_zero_stacks(self, tmp_path):
        """Strategy should prefer stacks where RI=0 (no blocking)."""
        # Setup: stack at (B01,1,1) has container retrieved AFTER new one (RI=0)
        #        stack at (B01,1,2) has container retrieved BEFORE new one (RI=1)
        events = [
            {"event_id": "E1", "timestamp": "t1", "type": "DISCHARGE",
             "container_id": "NEW", "size": 20, "weight_class": "MEDIUM",
             "vessel_id": "V01", "port_of_discharge": "P1",
             "departure_time": "2025-01-10T00:00:00Z"},
            {"event_id": "E2", "timestamp": "t2", "type": "LOAD",
             "container_id": "EARLY"},  # seq=0
            {"event_id": "E3", "timestamp": "t3", "type": "LOAD",
             "container_id": "NEW"},    # seq=1
            {"event_id": "E4", "timestamp": "t4", "type": "LOAD",
             "container_id": "LATE"},   # seq=2
        ]
        events_path = tmp_path / "events.jsonl"
        with open(events_path, "w") as f:
            for ev in events:
                f.write(json.dumps(ev) + "\n")

        initial = make_initial_state([
            ("LATE", "B01", 1, 1, 1),   # seq=2, retrieved AFTER NEW → RI=0 if we place here
            ("EARLY", "B01", 1, 2, 1),  # seq=0, retrieved BEFORE NEW → RI=1 if we place here
        ])

        os.environ["DATA_DIR"] = str(tmp_path)
        try:
            layout = make_yard_layout(bays=4, rows=2, tiers=5)
            yard = YardState(layout)
            yard.load_initial_state(initial)

            strategy = SmartStackStrategy()
            strategy.initialize(layout, initial)

            ev = make_event("E1", "DISCHARGE", "NEW")
            pos = strategy.place_container(yard, ev)

            # Should NOT be placed on (B01,1,2) which has EARLY (RI=1)
            # Could be on (B01,1,1) with LATE (RI=0) or an empty stack (RI=0)
            if pos.block == "B01" and pos.bay == 1 and pos.row == 2:
                # Only acceptable if tier > 1 AND EARLY is above... no.
                # Should avoid this stack
                pytest.fail("Should have avoided RI=1 stack (B01,1,2)")
        finally:
            del os.environ["DATA_DIR"]

    def test_prefers_empty_stacks(self, tmp_path):
        """Strategy should prefer empty stacks (RI=0, height=0)."""
        events = [
            {"event_id": "E1", "timestamp": "t1", "type": "DISCHARGE",
             "container_id": "C1", "size": 20, "weight_class": "MEDIUM",
             "vessel_id": "V01", "port_of_discharge": "P1",
             "departure_time": "2025-01-10T00:00:00Z"},
        ]
        events_path = tmp_path / "events.jsonl"
        with open(events_path, "w") as f:
            for ev in events:
                f.write(json.dumps(ev) + "\n")

        os.environ["DATA_DIR"] = str(tmp_path)
        try:
            layout = make_yard_layout(bays=4, rows=2, tiers=5)
            yard = YardState(layout)
            yard.load_initial_state({"containers": []})

            strategy = SmartStackStrategy()
            strategy.initialize(layout, {"containers": []})

            ev = make_event("E1", "DISCHARGE", "C1")
            pos = strategy.place_container(yard, ev)

            # Should place on an empty stack (height=0, tier=1)
            assert pos.tier == 1
            assert yard.get_stack_height(pos.block, pos.bay, pos.row) == 0
        finally:
            del os.environ["DATA_DIR"]

    def test_no_violations_many_placements(self, tmp_path):
        """Many consecutive placements should never produce violations."""
        n = 30  # 4 bays * 2 rows * 5 tiers = 40 capacity; 30 is safe
        events = []
        for i in range(n):
            events.append({
                "event_id": f"E{i}", "timestamp": f"t{i}",
                "type": "DISCHARGE", "container_id": f"C{i}",
                "size": 20, "weight_class": "MEDIUM",
                "vessel_id": "V01", "port_of_discharge": "P1",
                "departure_time": "2025-01-10T00:00:00Z",
            })
        events_path = tmp_path / "events.jsonl"
        with open(events_path, "w") as f:
            for ev in events:
                f.write(json.dumps(ev) + "\n")

        os.environ["DATA_DIR"] = str(tmp_path)
        try:
            layout = make_yard_layout(bays=4, rows=2, tiers=5)
            yard = YardState(layout)
            yard.load_initial_state({"containers": []})

            strategy = SmartStackStrategy()
            strategy.initialize(layout, {"containers": []})

            for i in range(n):
                ev = make_event(f"E{i}", "DISCHARGE", f"C{i}")
                pos = strategy.place_container(yard, ev)
                assert yard.is_position_valid(pos), f"Invalid position for C{i}: {pos}"
                container = ev.to_container()
                success = yard.place_container(container, pos)
                assert success, f"Failed to place C{i} at {pos}"
        finally:
            del os.environ["DATA_DIR"]


# ---------------------------------------------------------------------------
# Tests: Callbacks
# ---------------------------------------------------------------------------

class TestCallbacks:
    """Test on_container_retrieved and on_event callbacks."""

    def test_on_container_retrieved_is_noop(self, tmp_path):
        """After retrieval, strategy should handle callback without error."""
        events = [
            {"event_id": "E1", "timestamp": "t1", "type": "LOAD",
             "container_id": "C1"},
        ]
        events_path = tmp_path / "events.jsonl"
        with open(events_path, "w") as f:
            for ev in events:
                f.write(json.dumps(ev) + "\n")

        initial = make_initial_state([("C1", "B01", 1, 1, 1)])

        os.environ["DATA_DIR"] = str(tmp_path)
        try:
            strategy = SmartStackStrategy()
            layout = make_yard_layout()
            strategy.initialize(layout, initial)

            assert "C1" in strategy._seq
            # on_container_retrieved should not crash
            strategy.on_container_retrieved("C1", Position("B01", 1, 1, 1), 0)
        finally:
            del os.environ["DATA_DIR"]

    def test_replaced_container_gets_correct_seq(self, tmp_path):
        """Container retrieved then re-placed should get NEVER_RETRIEVED if no further retrieval."""
        events = [
            # C1 is in initial state, gets retrieved (LOAD), then re-placed (DISCHARGE)
            {"event_id": 1, "timestamp": "t1", "type": "LOAD",
             "container_id": "C1"},
            {"event_id": 2, "timestamp": "t2", "type": "DISCHARGE",
             "container_id": "C1", "size": 20, "weight_class": "MEDIUM",
             "vessel_id": "V01", "port_of_discharge": "P1",
             "departure_time": "2025-01-10T00:00:00Z"},
            # C1 is not retrieved again
        ]
        events_path = tmp_path / "events.jsonl"
        with open(events_path, "w") as f:
            for ev in events:
                f.write(json.dumps(ev) + "\n")

        initial = make_initial_state([("C1", "B01", 1, 1, 1)])

        os.environ["DATA_DIR"] = str(tmp_path)
        try:
            strategy = SmartStackStrategy()
            layout = make_yard_layout()
            strategy.initialize(layout, initial)

            # Initial C1 should have seq=0 (first retrieval)
            assert strategy._seq["C1"] == 0

            # The DISCHARGE event_id=2 should have NEVER_RETRIEVED
            # because there's no LOAD after it
            assert strategy._placement_seq[2] == NEVER_RETRIEVED
        finally:
            del os.environ["DATA_DIR"]


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_full_yard_uses_fallback(self, tmp_path):
        """When yard is nearly full, fallback should find remaining space."""
        events = [
            {"event_id": "E1", "timestamp": "t1", "type": "DISCHARGE",
             "container_id": "NEW", "size": 20, "weight_class": "MEDIUM",
             "vessel_id": "V01", "port_of_discharge": "P1",
             "departure_time": "2025-01-10T00:00:00Z"},
        ]
        events_path = tmp_path / "events.jsonl"
        with open(events_path, "w") as f:
            for ev in events:
                f.write(json.dumps(ev) + "\n")

        # Fill yard to near capacity: 1 block, 2 bays, 2 rows, 3 tiers = 12 slots
        # Fill 11 of 12
        initial_containers = []
        cid = 0
        for bay in range(1, 3):
            for row in range(1, 3):
                for tier in range(1, 4):  # 3 tiers
                    if cid >= 11:
                        break
                    initial_containers.append(
                        (f"INIT{cid}", "B01", bay, row, tier))
                    cid += 1
                if cid >= 11:
                    break
            if cid >= 11:
                break

        initial = make_initial_state(initial_containers)

        os.environ["DATA_DIR"] = str(tmp_path)
        try:
            layout = make_yard_layout(bays=2, rows=2, tiers=3)
            yard = YardState(layout)
            yard.load_initial_state(initial)

            strategy = SmartStackStrategy()
            strategy.initialize(layout, initial)

            ev = make_event("E1", "DISCHARGE", "NEW")
            pos = strategy.place_container(yard, ev)

            assert pos is not None
            assert yard.is_position_valid(pos)
        finally:
            del os.environ["DATA_DIR"]

    def test_never_retrieved_on_bottom(self, tmp_path):
        """NEVER_RETRIEVED containers should act as safe foundations."""
        events = [
            {"event_id": "E1", "timestamp": "t1", "type": "DISCHARGE",
             "container_id": "C1", "size": 20, "weight_class": "MEDIUM",
             "vessel_id": "V01", "port_of_discharge": "P1",
             "departure_time": "2025-01-10T00:00:00Z"},
            {"event_id": "E2", "timestamp": "t2", "type": "LOAD",
             "container_id": "C1"},
        ]
        events_path = tmp_path / "events.jsonl"
        with open(events_path, "w") as f:
            for ev in events:
                f.write(json.dumps(ev) + "\n")

        # INIT_NR is never retrieved — perfect foundation
        initial = make_initial_state([("INIT_NR", "B01", 1, 1, 1)])

        os.environ["DATA_DIR"] = str(tmp_path)
        try:
            layout = make_yard_layout(bays=2, rows=2, tiers=5)
            yard = YardState(layout)
            yard.load_initial_state(initial)

            strategy = SmartStackStrategy()
            strategy.initialize(layout, initial)

            # C1 has seq=0, INIT_NR has seq=∞. Placing C1 on top of INIT_NR is RI=0
            ev = make_event("E1", "DISCHARGE", "C1")
            pos = strategy.place_container(yard, ev)

            # The placement should be valid
            assert pos is not None
            assert yard.is_position_valid(pos)
        finally:
            del os.environ["DATA_DIR"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
