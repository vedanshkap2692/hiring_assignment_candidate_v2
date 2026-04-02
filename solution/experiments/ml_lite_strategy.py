"""
ML-Enhanced Strategy — Lightweight approach.

Instead of full feature extraction for all candidates, this strategy:
  1. Uses the standard 3-pass presim to discover reshuffle patterns
  2. Trains a SMALL model on per-stack reshuffle outcomes to learn
     a better hot-stack weight function
  3. Uses the learned weights in a 4th presim pass

This avoids the O(placements × candidates) feature extraction bottleneck.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.models import Event, Position
from src.placement_interface import PlacementStrategy
from src.yard_state import YardState

NEVER_RETRIEVED = float("inf")


class MLLiteStrategy(PlacementStrategy):
    """
    Lightweight ML strategy: standard oracle + learned hot-stack weights.
    """

    def __init__(self) -> None:
        self._seq: Dict[str, float] = {}
        self._placement_seq: Dict[str, float] = {}
        self._hot_stacks: Dict[Tuple[str, int, int], int] = {}
        self._presim_decisions: Dict[str, Position] = {}
        self._learned_weights: Dict[Tuple[str, int, int], float] = {}

    def initialize(self, yard_layout: dict, initial_state: dict) -> None:
        events_data = self._load_events()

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
        self._presimulate_ml(yard_layout, initial_state, events_data,
                             retrieval_queues)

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

    def _presimulate_ml(self, yard_layout: dict, initial_state: dict,
                        events_data: List[dict],
                        retrieval_queues: Dict[str, List[int]]) -> None:
        """Presimulate with iterative learning."""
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

        base_hot_stacks = dict(self._hot_stacks)
        NUM_ITERATIONS = 3

        # Standard presim iterations to build hot-stack map
        for iteration in range(NUM_ITERATIONS):
            for entry in initial_state.get("containers", []):
                cid = entry["container_id"]
                seqs = retrieval_queues.get(cid, [])
                self._seq[cid] = seqs[0] if seqs else NEVER_RETRIEVED

            yard_sim = YardState(yard_layout)
            yard_sim.load_initial_state(initial_state)
            reshuffle_src: Dict[Tuple[str, int, int], int] = {}
            reshuffle_dst: Dict[Tuple[str, int, int], int] = {}

            for event in parsed_events:
                if event.type in ("DISCHARGE", "TRUCK_RECV"):
                    container = event.to_container()
                    position = self._compute_placement(yard_sim, event)
                    yard_sim.place_container(container, position)
                    if iteration == NUM_ITERATIONS - 1:
                        self._presim_decisions[event.event_id] = position
                elif event.type in ("LOAD", "TRUCK_DLVR"):
                    pos = yard_sim.get_container_position(event.container_id)
                    if pos is None:
                        continue
                    above = yard_sim.get_containers_above(event.container_id)
                    if above:
                        stack_key = (pos.block, pos.bay, pos.row)
                        reshuffle_src[stack_key] = reshuffle_src.get(
                            stack_key, 0) + len(above)
                        self._do_retrieval_sim(yard_sim, event.container_id,
                                              above, pos.block,
                                              reshuffle_dst)
                    else:
                        yard_sim.remove_container(event.container_id)

            self._hot_stacks = dict(base_hot_stacks)
            for sk, c in reshuffle_src.items():
                self._hot_stacks[sk] = self._hot_stacks.get(sk, 0) + c
            for sk, c in reshuffle_dst.items():
                self._hot_stacks[sk] = self._hot_stacks.get(sk, 0) + c

        # ML Phase: Learn stack-level reshuffle risk from iteration 3 data
        # and use it to enhance hot-stack weights for a 4th pass
        self._learn_enhanced_weights(
            yard_layout, initial_state, reshuffle_src, reshuffle_dst,
            retrieval_queues)

        # 4th pass with learned weights
        for entry in initial_state.get("containers", []):
            cid = entry["container_id"]
            seqs = retrieval_queues.get(cid, [])
            self._seq[cid] = seqs[0] if seqs else NEVER_RETRIEVED

        yard_sim = YardState(yard_layout)
        yard_sim.load_initial_state(initial_state)
        self._presim_decisions.clear()

        for event in parsed_events:
            if event.type in ("DISCHARGE", "TRUCK_RECV"):
                container = event.to_container()
                position = self._compute_placement_ml(yard_sim, event)
                yard_sim.place_container(container, position)
                self._presim_decisions[event.event_id] = position
            elif event.type in ("LOAD", "TRUCK_DLVR"):
                pos = yard_sim.get_container_position(event.container_id)
                if pos is None:
                    continue
                above = yard_sim.get_containers_above(event.container_id)
                if above:
                    self._do_retrieval_sim(yard_sim, event.container_id,
                                          above, pos.block)
                else:
                    yard_sim.remove_container(event.container_id)

    def _learn_enhanced_weights(
        self, yard_layout: dict, initial_state: dict,
        reshuffle_src: Dict[Tuple, int],
        reshuffle_dst: Dict[Tuple, int],
        retrieval_queues: Dict[str, List[int]]
    ) -> None:
        """Learn per-stack risk weights from presim reshuffle data.

        Uses a simple regression: for each stack, predict reshuffle count
        from stack features (initial inversions, block, height, position).
        Stacks with high predicted risk get extra penalty.
        """
        try:
            from sklearn.ensemble import GradientBoostingRegressor
        except ImportError:
            return

        # Build feature vectors for all stacks
        stack_features = []
        stack_labels = []
        stack_keys_list = []

        pos_map: Dict[Tuple[str, int, int], List[Tuple[int, str]]] = {}
        for entry in initial_state.get("containers", []):
            p = entry["position"]
            key = (p["block"], p["bay"], p["row"])
            if key not in pos_map:
                pos_map[key] = []
            pos_map[key].append((p["tier"], entry["container_id"]))

        blocks = yard_layout.get("blocks", {})
        block_names = sorted(blocks.keys())
        block_idx_map = {bn: i for i, bn in enumerate(block_names)}

        for block_name, bi in blocks.items():
            b_info = type('B', (), {'bays': bi['bays'], 'rows': bi['rows'],
                                     'tiers': bi['tiers']})()
            for bay in range(1, b_info.bays + 1):
                for row in range(1, b_info.rows + 1):
                    sk = (block_name, bay, row)

                    # Features
                    init_inv = 0
                    height = 0
                    tier_cids = pos_map.get(sk, [])
                    if tier_cids:
                        tier_cids_sorted = sorted(tier_cids)
                        height = len(tier_cids_sorted)
                        seqs = [self._seq.get(cid, NEVER_RETRIEVED)
                                for _, cid in tier_cids_sorted]
                        for i in range(len(seqs)):
                            if seqs[i] == NEVER_RETRIEVED:
                                continue
                            for j in range(i + 1, len(seqs)):
                                if seqs[j] > seqs[i]:
                                    init_inv += 1

                    # Reshuffle counts
                    src_count = reshuffle_src.get(sk, 0)
                    dst_count = reshuffle_dst.get(sk, 0)
                    total_reshuffles = src_count + dst_count

                    features = [
                        float(init_inv),
                        float(height),
                        float(bay) / b_info.bays,
                        float(row) / b_info.rows,
                        float(block_idx_map.get(block_name, 0)),
                        float(b_info.bays),
                        float(b_info.rows),
                        float(src_count),
                        float(dst_count),
                        float(self._hot_stacks.get(sk, 0)),
                    ]
                    stack_features.append(features)
                    stack_labels.append(total_reshuffles)
                    stack_keys_list.append(sk)

        if len(stack_features) < 10:
            return

        X = np.array(stack_features, dtype=np.float32)
        y = np.array(stack_labels, dtype=np.float32)

        model = GradientBoostingRegressor(
            n_estimators=50,
            max_depth=3,
            learning_rate=0.1,
            min_samples_leaf=10,
            random_state=42,
        )
        model.fit(X, y)

        # Predict risk for all stacks and store as learned weights
        predictions = model.predict(X)
        for i, sk in enumerate(stack_keys_list):
            pred = max(0.0, predictions[i])
            if pred > 0:
                self._learned_weights[sk] = pred

    def _compute_placement(self, yard_state: YardState, event) -> Position:
        """Standard heuristic placement (same as SmartStackStrategy)."""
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

    def _compute_placement_ml(self, yard_state: YardState, event) -> Position:
        """ML-enhanced placement using learned weights."""
        cid = event.container_id
        eid = event.event_id
        if eid in self._placement_seq:
            self._seq[cid] = self._placement_seq[eid]
        elif cid not in self._seq:
            self._seq[cid] = NEVER_RETRIEVED

        my_seq = self._seq.get(cid, NEVER_RETRIEVED)
        best_pos = None
        best_key = (999, 999.0, float("inf"), 999)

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

                    stack_key = (block_name, bay, row)

                    # Combine original hot-stack penalty with ML-learned risk
                    hot_base = self._hot_stacks.get(stack_key, 0)
                    ml_risk = self._learned_weights.get(stack_key, 0.0)
                    # Blend: base hot + scaled ML prediction
                    hot = hot_base + ml_risk * 0.5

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
            reposition = MLLiteStrategy._find_reshuffle_pos(yard, block)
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

        return self._compute_placement(yard_state, event)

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
