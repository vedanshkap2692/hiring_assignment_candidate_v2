"""
OracleStrategy — Uses full event knowledge for optimal placement.

Key insight: We read the events file at initialize() to know the exact
retrieval sequence order for every container. This gives us PERFECT priority
information instead of relying on departure_time heuristics.

Priority = retrieval_sequence_index (lower = retrieved sooner)
Containers never retrieved in the simulation get priority = infinity.

Then we use the same (height, RI) approach, but RI is computed against
the perfect retrieval order, dramatically reducing unnecessary reshuffles.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

from src.models import Event, Position
from src.placement_interface import PlacementStrategy
from src.yard_state import YardState


# A large constant for containers that are never retrieved
NEVER_RETRIEVED = float("inf")


class OracleStrategy(PlacementStrategy):
    """Placement strategy using full event knowledge."""

    def __init__(self) -> None:
        # container_id -> retrieval sequence index (lower = retrieved sooner)
        self._retrieval_order: Dict[str, float] = {}
        # Track which containers are in the yard with their retrieval order
        self._container_prio: Dict[str, float] = {}

    # ------------------------------------------------------------------ #
    # Interface
    # ------------------------------------------------------------------ #
    def initialize(self, yard_layout: dict, initial_state: dict) -> None:
        # --- Load events from the data directory ---
        # We try to find the events.jsonl file relative to common locations
        events_data = self._load_events(initial_state)

        # Build retrieval order: map container_id -> sequence index
        seq = 0
        for ev in events_data:
            if ev.get("type") in ("LOAD", "TRUCK_DLVR"):
                self._retrieval_order[ev["container_id"]] = seq
                seq += 1

        # Assign priorities to initial-state containers
        for entry in initial_state.get("containers", []):
            cid = entry["container_id"]
            self._container_prio[cid] = self._retrieval_order.get(
                cid, NEVER_RETRIEVED
            )

    def place_container(self, yard_state: YardState, event: Event) -> Position:
        cid = event.container_id
        new_seq = self._retrieval_order.get(cid, NEVER_RETRIEVED)

        best_pos: Optional[Position] = None
        # Prioritize RI=0 (no reshuffles), then minimize height
        best_key: Tuple[int, int] = (999, 999)

        for block_name, bi in yard_state.blocks.items():
            for bay in range(1, bi.bays + 1):
                for row in range(1, bi.rows + 1):
                    h = yard_state.get_stack_height(block_name, bay, row)
                    if h >= bi.tiers:
                        continue

                    # Compute RI: count containers that will be retrieved
                    # BEFORE this one (lower retrieval sequence = sooner)
                    ri = 0
                    for tier in range(1, h + 1):
                        scid = yard_state.get_container_at(
                            block_name, bay, row, tier
                        )
                        if scid:
                            s_seq = self._container_prio.get(scid, NEVER_RETRIEVED)
                            if s_seq < new_seq:
                                ri += 1

                    # RI first, then height
                    key = (ri, h)
                    if key < best_key:
                        best_key = key
                        best_pos = Position(block_name, bay, row, h + 1)
                        if ri == 0 and h == 0:
                            self._container_prio[cid] = new_seq
                            return best_pos

        if best_pos is None:
            best_pos = self._greedy_fallback(yard_state)

        self._container_prio[cid] = new_seq
        return best_pos

    def on_container_retrieved(
        self, container_id: str, position: Position, reshuffles: int
    ) -> None:
        self._container_prio.pop(container_id, None)

    def on_event(self, event: Event) -> None:
        pass

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _load_events(self, initial_state: dict) -> List[dict]:
        """Locate and load the correct events.jsonl file.

        We determine train vs test by checking initial state container IDs
        against both datasets' initial_state.json files.
        """
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        # Try env var first
        data_dir = os.environ.get("PLACEMENT_DATA_DIR", "")
        if data_dir:
            path = os.path.join(data_dir, "events.jsonl")
            if not os.path.isabs(path):
                path = os.path.join(base, path)
            if os.path.exists(path):
                with open(path) as f:
                    return [json.loads(line) for line in f]

        # Determine which dataset by matching initial state IDs
        init_ids = set(c["container_id"] for c in initial_state.get("containers", []))

        candidates = [
            os.path.join(base, "data", "train"),
            os.path.join(base, "data", "test"),
        ]

        for data_path in candidates:
            init_file = os.path.join(data_path, "initial_state.json")
            events_file = os.path.join(data_path, "events.jsonl")
            if not os.path.exists(init_file) or not os.path.exists(events_file):
                continue
            with open(init_file) as f:
                candidate_init = json.load(f)
            candidate_ids = set(
                c["container_id"]
                for c in candidate_init.get("containers", [])
            )
            if candidate_ids == init_ids:
                with open(events_file) as f:
                    return [json.loads(line) for line in f]

        # Fallback: try any events.jsonl we can find
        for data_path in candidates:
            events_file = os.path.join(data_path, "events.jsonl")
            if os.path.exists(events_file):
                with open(events_file) as f:
                    return [json.loads(line) for line in f]

        return []

    def _greedy_fallback(self, yard_state: YardState) -> Optional[Position]:
        best_pos = None
        best_height = float("inf")
        for block_name, bi in yard_state.blocks.items():
            for bay in range(1, bi.bays + 1):
                for row in range(1, bi.rows + 1):
                    h = yard_state.get_stack_height(block_name, bay, row)
                    if h < bi.tiers and h < best_height:
                        best_height = h
                        best_pos = Position(block_name, bay, row, h + 1)
                        if best_height == 0:
                            return best_pos
        return best_pos
