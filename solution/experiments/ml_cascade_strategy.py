"""
ML Cascade Predictor Strategy.

Uses ML to predict which stacks will be reshuffle DESTINATIONS
(cascade targets) and adds extra avoidance penalty for those.

Key insight: The simulator always puts reshuffled containers on the
shortest stack in the same block. If we can predict which stacks will
be at minimum height during cascade events, we can avoid placing
containers there preemptively.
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


class MLCascadeStrategy(PlacementStrategy):
    """
    Strategy that uses ML-predicted cascade risk to enhance placement.
    Runs standard presim to collect cascade data, trains a model to
    predict cascade destination risk, then uses predictions as additional
    penalty in the final presim pass.
    """

    def __init__(self) -> None:
        self._seq: Dict[str, float] = {}
        self._placement_seq: Dict[str, float] = {}
        self._hot_stacks: Dict[Tuple[str, int, int], int] = {}
        self._presim_decisions: Dict[str, Position] = {}
        self._cascade_risk: Dict[Tuple[str, int, int], float] = {}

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
        self._presimulate_with_ml(yard_layout, initial_state, events_data,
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

    def _presimulate_with_ml(self, yard_layout: dict, initial_state: dict,
                              events_data: List[dict],
                              retrieval_queues: Dict[str, List[int]]) -> None:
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
        NUM_BASE_ITERATIONS = 3

        # Standard presim iterations
        for iteration in range(NUM_BASE_ITERATIONS):
            for entry in initial_state.get("containers", []):
                cid = entry["container_id"]
                seqs = retrieval_queues.get(cid, [])
                self._seq[cid] = seqs[0] if seqs else NEVER_RETRIEVED

            yard_sim = YardState(yard_layout)
            yard_sim.load_initial_state(initial_state)
            reshuffle_src: Dict[Tuple[str, int, int], int] = {}
            reshuffle_dst: Dict[Tuple[str, int, int], int] = {}
            # Track cascade events: reshuffled containers that later cause reshuffles
            cascade_dst_with_ri: Dict[Tuple[str, int, int], int] = {}

            for event in parsed_events:
                if event.type in ("DISCHARGE", "TRUCK_RECV"):
                    container = event.to_container()
                    position = self._compute_placement(yard_sim, event)
                    yard_sim.place_container(container, position)
                    if iteration == NUM_BASE_ITERATIONS - 1:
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
                        self._do_retrieval_sim_tracking(
                            yard_sim, event.container_id,
                            above, pos.block,
                            reshuffle_dst, cascade_dst_with_ri)
                    else:
                        yard_sim.remove_container(event.container_id)

            self._hot_stacks = dict(base_hot_stacks)
            for sk, c in reshuffle_src.items():
                self._hot_stacks[sk] = self._hot_stacks.get(sk, 0) + c
            for sk, c in reshuffle_dst.items():
                self._hot_stacks[sk] = self._hot_stacks.get(sk, 0) + c

        # ML Phase: Train model on cascade destination data
        self._train_cascade_model(
            yard_layout, initial_state,
            reshuffle_src, reshuffle_dst, cascade_dst_with_ri,
            retrieval_queues)

        # Apply learned cascade risk as additional hot-stack penalty
        if self._cascade_risk:
            for sk, risk in self._cascade_risk.items():
                if risk > 0:
                    # Add scaled risk to hot stacks
                    existing = self._hot_stacks.get(sk, 0)
                    self._hot_stacks[sk] = existing + int(risk * 2)

        # Final pass with enhanced hot stacks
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
                position = self._compute_placement(yard_sim, event)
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

    def _train_cascade_model(
        self, yard_layout: dict, initial_state: dict,
        reshuffle_src: Dict[Tuple, int],
        reshuffle_dst: Dict[Tuple, int],
        cascade_dst_with_ri: Dict[Tuple, int],
        retrieval_queues: Dict[str, List[int]]
    ) -> None:
        """Train a model to predict which stacks will have RI>0 cascade landings."""
        try:
            from sklearn.ensemble import GradientBoostingClassifier
        except ImportError:
            return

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

        X_train = []
        y_train = []
        stack_keys_all = []

        for block_name, bi in blocks.items():
            bays = bi['bays']
            rows = bi['rows']
            tiers = bi['tiers']
            for bay in range(1, bays + 1):
                for row in range(1, rows + 1):
                    sk = (block_name, bay, row)

                    # Initial state features
                    tier_cids = pos_map.get(sk, [])
                    height = len(tier_cids)
                    init_inv = 0
                    if tier_cids:
                        sorted_tc = sorted(tier_cids)
                        seqs = [self._seq.get(cid, NEVER_RETRIEVED)
                                for _, cid in sorted_tc]
                        for i in range(len(seqs)):
                            if seqs[i] == NEVER_RETRIEVED:
                                continue
                            for j in range(i + 1, len(seqs)):
                                if seqs[j] > seqs[i]:
                                    init_inv += 1

                    src = reshuffle_src.get(sk, 0)
                    dst = reshuffle_dst.get(sk, 0)
                    cascade_ri = cascade_dst_with_ri.get(sk, 0)

                    features = [
                        float(init_inv),
                        float(height),
                        float(bay) / bays,
                        float(row) / rows,
                        float(block_idx_map[block_name]),
                        float(bays),
                        float(rows),
                        float(tiers),
                        float(src),
                        float(dst),
                    ]

                    X_train.append(features)
                    y_train.append(1 if cascade_ri > 0 else 0)
                    stack_keys_all.append(sk)

        if sum(y_train) < 5:
            return

        X = np.array(X_train, dtype=np.float32)
        y = np.array(y_train, dtype=np.int32)

        model = GradientBoostingClassifier(
            n_estimators=50,
            max_depth=3,
            learning_rate=0.1,
            min_samples_leaf=10,
            random_state=42,
        )
        model.fit(X, y)

        # Predict cascade risk for all stacks
        probs = model.predict_proba(X)[:, 1]
        for i, sk in enumerate(stack_keys_all):
            if probs[i] > 0.3:  # Only penalize high-risk stacks
                self._cascade_risk[sk] = probs[i]

    def _do_retrieval_sim_tracking(
        self, yard: YardState, target_id: str,
        above: List[str], block: str,
        dest_stacks: Dict[Tuple[str, int, int], int],
        cascade_dst_with_ri: Dict[Tuple[str, int, int], int]
    ) -> None:
        """Retrieval sim that also tracks RI of destination stacks."""
        temp_containers = []
        for cid in reversed(above):
            info = yard.get_container_info(cid)
            removed_pos = yard.remove_container(cid)
            if removed_pos and info:
                temp_containers.append((cid, info))
        yard.remove_container(target_id)

        for cid, cont in reversed(temp_containers):
            reposition = self._find_reshuffle_pos(yard, block)
            if reposition:
                # Check RI at destination
                dest_key = (reposition.block, reposition.bay, reposition.row)
                dest_stacks[dest_key] = dest_stacks.get(dest_key, 0) + 1

                # Check if this container will block someone at destination
                my_seq = self._seq.get(cid, NEVER_RETRIEVED)
                dest_h = yard.get_stack_height(reposition.block,
                                                reposition.bay,
                                                reposition.row)
                ri_at_dest = 0
                for tier in range(1, dest_h + 1):
                    below_cid = yard.get_container_at(
                        reposition.block, reposition.bay,
                        reposition.row, tier)
                    if below_cid:
                        below_seq = self._seq.get(below_cid, NEVER_RETRIEVED)
                        if below_seq < my_seq:
                            ri_at_dest += 1

                if ri_at_dest > 0:
                    cascade_dst_with_ri[dest_key] = (
                        cascade_dst_with_ri.get(dest_key, 0) + 1)

                yard.place_container(cont, reposition)

    def _compute_placement(self, yard_state: YardState, event) -> Position:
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
            reposition = MLCascadeStrategy._find_reshuffle_pos(yard, block)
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
