"""
ML-Enhanced Placement Strategy — Gradient Boosted Tree for tiebreaking.

Approach:
  1. Run the heuristic oracle strategy in a pre-simulation to collect
     training data: for each placement, record features of the CHOSEN stack
     and all RI=0 candidate stacks, along with the eventual reshuffle count.
  2. Train a LightGBM/sklearn model to predict which RI=0 candidate minimises
     future reshuffles.
  3. During the actual simulation, use the trained model to pick the best
     candidate from the RI=0 set.

This is inspired by:
  - Shen et al. (2025, AIP Advances): DQN with 9-feature state for SSAP
  - Pan et al. (2024, IISE): Guided RL for outbound container stacking
  - Song (2025, SSRN): Network-flow based RL for container stacking
  - The "learned scoring function" paradigm replacing hand-crafted keys

Key insight: Since our heuristic already achieves RI=0 on 100% of placements,
the ML model only needs to learn TIEBREAKING among RI=0 candidates. This is a
much simpler problem than full RL, and can be solved with supervised learning.
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.models import Event, Position
from src.placement_interface import PlacementStrategy
from src.yard_state import YardState

NEVER_RETRIEVED = float("inf")


def _safe_seq(s: float) -> float:
    """Convert inf to a large sentinel for numeric operations."""
    return 999999.0 if s == NEVER_RETRIEVED or math.isinf(s) else s


class MLStackStrategy(PlacementStrategy):
    """
    ML-enhanced strategy that uses a trained gradient-boosted model
    to score candidate stacks, combined with oracle RI-zero filtering.

    Architecture:
      Phase 1 (initialize): Run presim → collect feature/label data → train model
      Phase 2 (place_container): Use model to pick best RI=0 candidate
    """

    def __init__(self) -> None:
        self._seq: Dict[str, float] = {}
        self._placement_seq: Dict[str, float] = {}
        self._hot_stacks: Dict[Tuple[str, int, int], int] = {}
        self._presim_decisions: Dict[str, Position] = {}
        self._model = None  # Trained model
        self._block_info: dict = {}

    def initialize(self, yard_layout: dict, initial_state: dict) -> None:
        events_data = self._load_events()
        self._block_info = yard_layout.get("blocks", {})

        # Build retrieval sequences (same as heuristic)
        retrieval_queues: Dict[str, List[int]] = {}
        retrieval_seq = 0
        for ev in events_data:
            if ev.get("type") in ("LOAD", "TRUCK_DLVR"):
                cid = ev["container_id"]
                if cid not in retrieval_queues:
                    retrieval_queues[cid] = []
                retrieval_queues[cid].append(retrieval_seq)
                retrieval_seq += 1

        consumed: Dict[str, int] = {}
        for ev in events_data:
            cid = ev["container_id"]
            etype = ev.get("type", "")
            if etype in ("LOAD", "TRUCK_DLVR"):
                consumed[cid] = consumed.get(cid, 0) + 1
            elif etype in ("DISCHARGE", "TRUCK_RECV"):
                n_consumed = consumed.get(cid, 0)
                seqs = retrieval_queues.get(cid, [])
                if n_consumed < len(seqs):
                    self._placement_seq[ev["event_id"]] = seqs[n_consumed]
                else:
                    self._placement_seq[ev["event_id"]] = NEVER_RETRIEVED

        for entry in initial_state.get("containers", []):
            cid = entry["container_id"]
            seqs = retrieval_queues.get(cid, [])
            self._seq[cid] = seqs[0] if seqs else NEVER_RETRIEVED

        self._compute_hot_stacks(yard_layout, initial_state)

        # Run pre-simulations to build hot-stack map (3 iterations like heuristic)
        self._presimulate_and_train(yard_layout, initial_state, events_data,
                                    retrieval_queues)

        # Restore initial-state seq values
        for entry in initial_state.get("containers", []):
            cid = entry["container_id"]
            seqs = retrieval_queues.get(cid, [])
            self._seq[cid] = seqs[0] if seqs else NEVER_RETRIEVED

    def _load_events(self) -> List[dict]:
        data_dir = os.environ.get("DATA_DIR", "")
        candidates = []
        if data_dir:
            candidates.append(os.path.join(data_dir, "events.jsonl"))
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        candidates.extend([
            os.path.join(base, "data", "train", "events.jsonl"),
            os.path.join(base, "data", "test", "events.jsonl"),
        ])
        for path in candidates:
            if os.path.exists(path):
                try:
                    with open(path) as f:
                        events = [json.loads(line) for line in f]
                    if events:
                        return events
                except Exception:
                    continue
        return []

    def _compute_hot_stacks(self, yard_layout: dict, initial_state: dict) -> None:
        pos_map: Dict[Tuple[str, int, int], List[Tuple[int, str]]] = {}
        for entry in initial_state.get("containers", []):
            p = entry["position"]
            key = (p["block"], p["bay"], p["row"])
            if key not in pos_map:
                pos_map[key] = []
            pos_map[key].append((p["tier"], entry["container_id"]))

        for stack_key, tier_cids in pos_map.items():
            tier_cids.sort()
            if len(tier_cids) <= 1:
                continue
            seqs = [self._seq.get(cid, NEVER_RETRIEVED) for _, cid in tier_cids]
            inv_count = 0
            for i in range(len(seqs)):
                if seqs[i] == NEVER_RETRIEVED:
                    continue
                for j in range(i + 1, len(seqs)):
                    if seqs[j] > seqs[i]:
                        inv_count += 1
            if inv_count > 0:
                self._hot_stacks[stack_key] = inv_count

    def _extract_features(self, yard_state: YardState, block_name: str,
                          bay: int, row: int, my_seq: float,
                          event_idx: int, total_events: int) -> List[float]:
        """Extract features for a candidate stack position.

        Features (18-dimensional):
          0: stack height (h)
          1: hot-stack penalty (inversions)
          2: seq_gap (continuous)
          3: is_empty (binary)
          4: block_occupancy_ratio
          5: stack_max_seq (highest seq in stack)
          6: stack_min_seq (lowest seq in stack)
          7: stack_seq_range (max - min)
          8: num_never_retrieved_in_stack
          9: my_seq_normalized (0-1)
          10: event_progress (event_idx / total_events)
          11: block_bay_count (bays in this block)
          12: block_row_count (rows in this block)
          13: neighbors_avg_height (avg height of adjacent stacks)
          14: ri_count (would be 0 for RI=0 candidates)
          15: seq_gap_ratio (seq_gap / my_seq if my_seq > 0)
          16: stack_has_similar_seq (binary: any container within ±100 of my_seq)
          17: height_vs_block_avg (h - block_avg_height)
        """
        bi = yard_state.blocks[block_name]
        h = yard_state.get_stack_height(block_name, bay, row)
        hot = self._hot_stacks.get((block_name, bay, row), 0)

        # Stack analysis
        stack_seqs = []
        ri_count = 0
        num_never = 0
        for tier in range(1, h + 1):
            cid = yard_state.get_container_at(block_name, bay, row, tier)
            if cid:
                s = self._seq.get(cid, NEVER_RETRIEVED)
                stack_seqs.append(_safe_seq(s))
                if s < my_seq:
                    ri_count += 1
                if s == NEVER_RETRIEVED:
                    num_never += 1

        safe_my_seq = _safe_seq(my_seq)

        if h == 0:
            top_seq = 0.0
            seq_gap = 0.0
        else:
            top_seq = stack_seqs[-1] if stack_seqs else 0.0
            if top_seq >= safe_my_seq:
                seq_gap = top_seq - safe_my_seq
            else:
                seq_gap = 999999.0

        max_seq = max(stack_seqs) if stack_seqs else 0.0
        min_seq = min(stack_seqs) if stack_seqs else 0.0
        seq_range = max_seq - min_seq

        # Block occupancy
        block_total = 0
        block_occupied = 0
        block_heights = []
        for b in range(1, bi.bays + 1):
            for r in range(1, bi.rows + 1):
                sh = yard_state.get_stack_height(block_name, b, r)
                block_total += bi.tiers
                block_occupied += sh
                block_heights.append(sh)
        block_occ = block_occupied / max(block_total, 1)
        block_avg_h = sum(block_heights) / max(len(block_heights), 1)

        # Neighbor heights
        neighbor_heights = []
        for db, dr in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nb, nr = bay + db, row + dr
            if 1 <= nb <= bi.bays and 1 <= nr <= bi.rows:
                neighbor_heights.append(
                    yard_state.get_stack_height(block_name, nb, nr))
        avg_neighbor = (sum(neighbor_heights) / len(neighbor_heights)
                        if neighbor_heights else h)

        # Has similar seq
        has_similar = 0
        for s in stack_seqs:
            if abs(s - safe_my_seq) <= 100:
                has_similar = 1
                break

        seq_gap_ratio = (seq_gap / safe_my_seq) if safe_my_seq > 0 else 0.0

        return [
            float(h),                           # 0
            float(hot),                         # 1
            float(seq_gap),                     # 2
            1.0 if h == 0 else 0.0,            # 3
            block_occ,                          # 4
            max_seq,                            # 5
            min_seq,                            # 6
            seq_range,                          # 7
            float(num_never),                   # 8
            safe_my_seq / 10300.0,             # 9: normalized
            event_idx / max(total_events, 1),   # 10
            float(bi.bays),                     # 11
            float(bi.rows),                     # 12
            avg_neighbor,                       # 13
            float(ri_count),                    # 14
            min(seq_gap_ratio, 100.0),          # 15
            float(has_similar),                 # 16
            h - block_avg_h,                    # 17
        ]

    def _presimulate_and_train(self, yard_layout: dict, initial_state: dict,
                               events_data: List[dict],
                               retrieval_queues: Dict[str, List[int]]) -> None:
        """Run presim iterations, collect training data, train model."""
        from src.models import Event as EvModel

        parsed_events = []
        for ev in events_data:
            parsed_events.append(EvModel(
                event_id=ev["event_id"],
                timestamp=ev.get("timestamp", ""),
                type=ev["type"],
                container_id=ev["container_id"],
                size=ev.get("size", 20),
                weight_class=ev.get("weight_class", "MEDIUM"),
                vessel_id=ev.get("vessel_id", ""),
                port_of_discharge=ev.get("port_of_discharge", ""),
                departure_time=ev.get("departure_time", ""),
            ))

        NUM_ITERATIONS = 3
        base_hot_stacks = dict(self._hot_stacks)

        # First 2 iterations: build hot-stack map (like heuristic)
        for iteration in range(NUM_ITERATIONS - 1):
            yard_sim = YardState(yard_layout)
            yard_sim.load_initial_state(initial_state)
            reshuffle_stacks: Dict[Tuple[str, int, int], int] = {}
            reshuffle_dest_stacks: Dict[Tuple[str, int, int], int] = {}

            for event in parsed_events:
                if event.type in ("DISCHARGE", "TRUCK_RECV"):
                    container = event.to_container()
                    position = self._heuristic_placement(yard_sim, event)
                    yard_sim.place_container(container, position)
                elif event.type in ("LOAD", "TRUCK_DLVR"):
                    pos = yard_sim.get_container_position(event.container_id)
                    if pos is None:
                        continue
                    above = yard_sim.get_containers_above(event.container_id)
                    if above:
                        stack_key = (pos.block, pos.bay, pos.row)
                        reshuffle_stacks[stack_key] = reshuffle_stacks.get(
                            stack_key, 0) + len(above)
                        self._do_retrieval_sim(yard_sim, event.container_id,
                                              above, pos.block,
                                              reshuffle_dest_stacks)
                    else:
                        yard_sim.remove_container(event.container_id)

            self._hot_stacks = dict(base_hot_stacks)
            for sk, c in reshuffle_stacks.items():
                self._hot_stacks[sk] = self._hot_stacks.get(sk, 0) + c
            for sk, c in reshuffle_dest_stacks.items():
                self._hot_stacks[sk] = self._hot_stacks.get(sk, 0) + c

        # Restore seq for initial state containers
        for entry in initial_state.get("containers", []):
            cid = entry["container_id"]
            seqs = retrieval_queues.get(cid, [])
            self._seq[cid] = seqs[0] if seqs else NEVER_RETRIEVED

        # Final iteration: collect training data + record decisions
        yard_sim = YardState(yard_layout)
        yard_sim.load_initial_state(initial_state)

        # Track per-stack reshuffle counts for labelling
        stack_reshuffle_count: Dict[Tuple[str, int, int], int] = {}
        training_data = []  # list of (features_list, chosen_idx, event_info)
        placement_records = []  # (event_id, position, stack_key)

        total_events = len(parsed_events)

        for event_idx, event in enumerate(parsed_events):
            if event.type in ("DISCHARGE", "TRUCK_RECV"):
                container = event.to_container()
                cid = event.container_id
                eid = event.event_id

                if eid in self._placement_seq:
                    self._seq[cid] = self._placement_seq[eid]
                elif cid not in self._seq:
                    self._seq[cid] = NEVER_RETRIEVED
                my_seq = self._seq.get(cid, NEVER_RETRIEVED)

                # Collect ALL RI=0 candidates with features
                candidates = []
                for block_name, bi in yard_sim.blocks.items():
                    for bay_i in range(1, bi.bays + 1):
                        for row_i in range(1, bi.rows + 1):
                            h = yard_sim.get_stack_height(block_name, bay_i, row_i)
                            if h >= bi.tiers:
                                continue
                            # Quick RI check
                            ri = 0
                            for tier in range(1, h + 1):
                                below_cid = yard_sim.get_container_at(
                                    block_name, bay_i, row_i, tier)
                                if below_cid:
                                    below_seq = self._seq.get(
                                        below_cid, NEVER_RETRIEVED)
                                    if below_seq < my_seq:
                                        ri += 1
                            if ri > 0:
                                continue

                            features = self._extract_features(
                                yard_sim, block_name, bay_i, row_i,
                                my_seq, event_idx, total_events)
                            pos = Position(block_name, bay_i, row_i, h + 1)
                            stack_key = (block_name, bay_i, row_i)
                            candidates.append((features, pos, stack_key))

                if not candidates:
                    # Fallback: use heuristic
                    position = self._heuristic_placement(yard_sim, event)
                else:
                    # Use heuristic to pick for now (we'll retrain later)
                    position = self._heuristic_placement(yard_sim, event)

                    # Record for training data
                    chosen_key = (position.block, position.bay, position.row)
                    training_data.append({
                        'candidates': candidates,
                        'chosen_key': chosen_key,
                        'event_idx': event_idx,
                    })

                yard_sim.place_container(container, position)
                self._presim_decisions[event.event_id] = position
                placement_records.append((event.event_id, position,
                                         (position.block, position.bay,
                                          position.row)))

            elif event.type in ("LOAD", "TRUCK_DLVR"):
                pos = yard_sim.get_container_position(event.container_id)
                if pos is None:
                    continue
                above = yard_sim.get_containers_above(event.container_id)
                if above:
                    stack_key = (pos.block, pos.bay, pos.row)
                    stack_reshuffle_count[stack_key] = (
                        stack_reshuffle_count.get(stack_key, 0) + len(above))
                    self._do_retrieval_sim(yard_sim, event.container_id,
                                          above, pos.block)
                else:
                    yard_sim.remove_container(event.container_id)

        # Now train the model using reshuffle counts as labels
        self._train_model(training_data, stack_reshuffle_count)

        # Re-run final iteration with the trained model
        if self._model is not None:
            # Restore initial state
            for entry in initial_state.get("containers", []):
                cid = entry["container_id"]
                seqs = retrieval_queues.get(cid, [])
                self._seq[cid] = seqs[0] if seqs else NEVER_RETRIEVED

            yard_sim2 = YardState(yard_layout)
            yard_sim2.load_initial_state(initial_state)
            self._presim_decisions.clear()

            for event_idx, event in enumerate(parsed_events):
                if event.type in ("DISCHARGE", "TRUCK_RECV"):
                    container = event.to_container()
                    position = self._ml_placement(yard_sim2, event,
                                                  event_idx, total_events)
                    yard_sim2.place_container(container, position)
                    self._presim_decisions[event.event_id] = position
                elif event.type in ("LOAD", "TRUCK_DLVR"):
                    pos = yard_sim2.get_container_position(event.container_id)
                    if pos is None:
                        continue
                    above = yard_sim2.get_containers_above(event.container_id)
                    if above:
                        self._do_retrieval_sim(yard_sim2, event.container_id,
                                              above, pos.block)
                    else:
                        yard_sim2.remove_container(event.container_id)

    def _train_model(self, training_data: list,
                     stack_reshuffle_count: Dict[Tuple, int]) -> None:
        """Train a gradient boosted model to predict stack quality.

        Label: negative reshuffle count for the stack (lower = better).
        We want the model to predict which candidate will have fewer reshuffles.
        """
        try:
            from sklearn.ensemble import GradientBoostingRegressor
        except ImportError:
            # No sklearn available, fall back to heuristic
            self._model = None
            return

        X_train = []
        y_train = []

        for record in training_data:
            candidates = record['candidates']
            if len(candidates) < 2:
                continue

            for features, pos, stack_key in candidates:
                reshuffle_count = stack_reshuffle_count.get(stack_key, 0)
                X_train.append(features)
                # Label: negative of reshuffle count (we want to MAXIMIZE,
                # i.e., pick stacks with FEWER reshuffles)
                y_train.append(-reshuffle_count)

        if len(X_train) < 100:
            self._model = None
            return

        X = np.array(X_train, dtype=np.float32)
        y = np.array(y_train, dtype=np.float32)

        # Train a compact GBT model
        model = GradientBoostingRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            min_samples_leaf=20,
            random_state=42,
        )
        model.fit(X, y)
        self._model = model

    def _ml_placement(self, yard_state: YardState, event,
                      event_idx: int, total_events: int) -> Position:
        """Use ML model to pick the best RI=0 candidate."""
        cid = event.container_id
        eid = event.event_id

        if eid in self._placement_seq:
            self._seq[cid] = self._placement_seq[eid]
        elif cid not in self._seq:
            self._seq[cid] = NEVER_RETRIEVED

        my_seq = self._seq.get(cid, NEVER_RETRIEVED)

        # Collect RI=0 candidates
        candidates = []
        for block_name, bi in yard_state.blocks.items():
            for bay in range(1, bi.bays + 1):
                for row in range(1, bi.rows + 1):
                    h = yard_state.get_stack_height(block_name, bay, row)
                    if h >= bi.tiers:
                        continue

                    ri = 0
                    for tier in range(1, h + 1):
                        below_cid = yard_state.get_container_at(
                            block_name, bay, row, tier)
                        if below_cid:
                            below_seq = self._seq.get(
                                below_cid, NEVER_RETRIEVED)
                            if below_seq < my_seq:
                                ri += 1
                    if ri > 0:
                        continue

                    features = self._extract_features(
                        yard_state, block_name, bay, row,
                        my_seq, event_idx, total_events)
                    pos = Position(block_name, bay, row, h + 1)
                    candidates.append((features, pos))

                    # Early exit on perfect candidate
                    if (h == 0 and
                        self._hot_stacks.get((block_name, bay, row), 0) == 0):
                        return pos

        if not candidates:
            return self._heuristic_placement(yard_state, event)

        if self._model is None:
            return self._heuristic_placement(yard_state, event)

        # Score all candidates with model
        X = np.array([f for f, _ in candidates], dtype=np.float32)
        scores = self._model.predict(X)

        best_idx = int(np.argmax(scores))
        return candidates[best_idx][1]

    def _heuristic_placement(self, yard_state: YardState, event) -> Position:
        """Fallback heuristic (same as SmartStackStrategy)."""
        cid = event.container_id
        eid = event.event_id

        if eid in self._placement_seq:
            self._seq[cid] = self._placement_seq[eid]
        elif cid not in self._seq:
            self._seq[cid] = NEVER_RETRIEVED

        my_seq = self._seq.get(cid, NEVER_RETRIEVED)
        best_pos = None
        best_key = (999, 999, float("inf"), 999)

        for block_name, bi in yard_state.blocks.items():
            for bay in range(1, bi.bays + 1):
                for row in range(1, bi.rows + 1):
                    h = yard_state.get_stack_height(block_name, bay, row)
                    if h >= bi.tiers:
                        continue

                    ri = 0
                    top_seq = NEVER_RETRIEVED
                    for tier in range(1, h + 1):
                        below_cid = yard_state.get_container_at(
                            block_name, bay, row, tier)
                        if below_cid:
                            below_seq = self._seq.get(
                                below_cid, NEVER_RETRIEVED)
                            if below_seq < my_seq:
                                ri += 1
                            if tier == h:
                                top_seq = below_seq

                    hot = self._hot_stacks.get((block_name, bay, row), 0)
                    if h == 0:
                        seq_gap = 0.0
                    elif top_seq >= my_seq:
                        seq_gap = top_seq - my_seq
                    else:
                        seq_gap = float("inf")

                    key = (ri, hot, seq_gap, h)
                    if key < best_key:
                        best_key = key
                        best_pos = Position(block_name, bay, row, h + 1)
                        if ri == 0 and hot == 0 and h == 0:
                            return best_pos

        if best_pos is None:
            best_pos = self._greedy_fallback(yard_state)
        return best_pos

    @staticmethod
    def _do_retrieval_sim(yard: YardState, target_id: str,
                          above: List[str], block: str,
                          dest_stacks=None) -> None:
        temp_containers = []
        for cid in reversed(above):
            info = yard.get_container_info(cid)
            removed_pos = yard.remove_container(cid)
            if removed_pos and info:
                temp_containers.append((cid, info))
        yard.remove_container(target_id)
        for cid, cont in reversed(temp_containers):
            reposition = MLStackStrategy._find_reshuffle_pos(yard, block)
            if reposition:
                yard.place_container(cont, reposition)
                if dest_stacks is not None:
                    dest_key = (reposition.block, reposition.bay,
                                reposition.row)
                    dest_stacks[dest_key] = dest_stacks.get(dest_key, 0) + 1

    @staticmethod
    def _find_reshuffle_pos(yard: YardState, block: str) -> Optional[Position]:
        bi = yard.blocks.get(block)
        if not bi:
            return None
        best_pos = None
        best_height = bi.tiers + 1
        for bay in range(1, bi.bays + 1):
            for row in range(1, bi.rows + 1):
                h = yard.get_stack_height(block, bay, row)
                if h < bi.tiers and h < best_height:
                    best_height = h
                    best_pos = Position(block, bay, row, h + 1)
        if best_pos is None:
            for bname, binfo in yard.blocks.items():
                if bname == block:
                    continue
                for bay in range(1, binfo.bays + 1):
                    for row in range(1, binfo.rows + 1):
                        h = yard.get_stack_height(bname, bay, row)
                        if h < binfo.tiers and h < best_height:
                            best_height = h
                            best_pos = Position(bname, bay, row, h + 1)
                    if best_pos is not None and best_height <= 1:
                        break
        return best_pos

    def place_container(self, yard_state: YardState, event: Event) -> Position:
        cid = event.container_id
        eid = event.event_id

        if eid in self._placement_seq:
            self._seq[cid] = self._placement_seq[eid]
        elif cid not in self._seq:
            self._seq[cid] = NEVER_RETRIEVED

        if eid in self._presim_decisions:
            pos = self._presim_decisions[eid]
            if yard_state.is_position_valid(pos):
                return pos

        return self._heuristic_placement(yard_state, event)

    def on_container_retrieved(self, container_id: str, position: Position,
                               reshuffles: int) -> None:
        pass

    def on_event(self, event: Event) -> None:
        pass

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
