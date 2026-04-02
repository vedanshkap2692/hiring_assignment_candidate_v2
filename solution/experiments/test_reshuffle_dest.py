#!/usr/bin/env python3
"""
Test: Track reshuffle DESTINATION stacks and penalize them in placement.

The simulator places reshuffled containers on the shortest stack in the
same block. If we place our containers on those stacks, they may interfere
with the reshuffled containers' retrieval sequence, causing MORE reshuffles.

Idea: Use pre-simulation to discover which stacks RECEIVE reshuffled
containers. Penalize those stacks in placement to keep them short/empty
as buffers for reshuffles.
"""
import json, os, sys, time, copy
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(__file__))

from src.models import Container, Event, Position
from src.placement_interface import PlacementStrategy
from src.yard_state import YardState
from src.simulator import Simulator
from src.scoring import compute_score

NEVER_RETRIEVED = float("inf")

data_dir = sys.argv[1] if len(sys.argv) > 1 else "data/train"

with open(os.path.join(data_dir, "events.jsonl")) as f:
    events_data = [json.loads(l) for l in f]
with open(os.path.join(data_dir, "initial_state.json")) as f:
    initial_state = json.load(f)
with open("data/yard_layout.json") as f:
    yard_layout = json.load(f)


def build_seqs(events_data, initial_state):
    """Build _seq and _placement_seq."""
    _seq = {}
    _placement_seq = {}
    retrieval_queues = {}
    retrieval_seq = 0
    for ev in events_data:
        if ev.get("type") in ("LOAD", "TRUCK_DLVR"):
            cid = ev["container_id"]
            if cid not in retrieval_queues:
                retrieval_queues[cid] = []
            retrieval_queues[cid].append(retrieval_seq)
            retrieval_seq += 1

    consumed = {}
    for ev in events_data:
        cid = ev["container_id"]
        etype = ev.get("type", "")
        if etype in ("LOAD", "TRUCK_DLVR"):
            consumed[cid] = consumed.get(cid, 0) + 1
        elif etype in ("DISCHARGE", "TRUCK_RECV"):
            n_consumed = consumed.get(cid, 0)
            seqs = retrieval_queues.get(cid, [])
            if n_consumed < len(seqs):
                _placement_seq[ev["event_id"]] = seqs[n_consumed]
            else:
                _placement_seq[ev["event_id"]] = NEVER_RETRIEVED

    for entry in initial_state.get("containers", []):
        cid = entry["container_id"]
        seqs = retrieval_queues.get(cid, [])
        if seqs:
            _seq[cid] = seqs[0]
        else:
            _seq[cid] = NEVER_RETRIEVED

    return _seq, _placement_seq


def compute_hot_stacks(initial_state, _seq):
    """Compute initial-state inversions."""
    hot_stacks = {}
    pos_map = {}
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
        seqs = [_seq.get(cid, NEVER_RETRIEVED) for _, cid in tier_cids]
        inv_count = 0
        for i in range(len(seqs)):
            if seqs[i] == NEVER_RETRIEVED:
                continue
            for j in range(i + 1, len(seqs)):
                if seqs[j] > seqs[i]:
                    inv_count += 1
        if inv_count > 0:
            hot_stacks[stack_key] = inv_count
    return hot_stacks


def presimulate(yard_layout, initial_state, events_data, _seq, _placement_seq, hot_stacks, track_dest=False):
    """Run pre-simulation. If track_dest=True, also return reshuffle destination stacks."""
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

    NUM_ITERATIONS = 2
    base_hot_stacks = dict(hot_stacks)
    presim_decisions = {}
    reshuffle_dest_stacks = {}  # (block, bay, row) -> count of containers reshuffled TO here

    for iteration in range(NUM_ITERATIONS):
        yard_sim = YardState(yard_layout)
        yard_sim.load_initial_state(initial_state)
        reshuffle_stacks = {}
        if iteration == NUM_ITERATIONS - 1:
            reshuffle_dest_stacks = {}

        for event in parsed_events:
            if event.type in ("DISCHARGE", "TRUCK_RECV"):
                container = event.to_container()
                position = compute_placement(yard_sim, event, _seq, _placement_seq, hot_stacks, reshuffle_dest_stacks if track_dest else None)
                yard_sim.place_container(container, position)
                if iteration == NUM_ITERATIONS - 1:
                    presim_decisions[event.event_id] = position
            elif event.type in ("LOAD", "TRUCK_DLVR"):
                pos = yard_sim.get_container_position(event.container_id)
                if pos is None:
                    continue
                above = yard_sim.get_containers_above(event.container_id)
                if above:
                    stack_key = (pos.block, pos.bay, pos.row)
                    reshuffle_stacks[stack_key] = reshuffle_stacks.get(stack_key, 0) + len(above)
                    # Simulate reshuffles and track destinations
                    do_retrieval_sim(yard_sim, event.container_id, above, pos.block,
                                   reshuffle_dest_stacks if (track_dest and iteration == NUM_ITERATIONS - 1) else None)
                else:
                    yard_sim.remove_container(event.container_id)

        hot_stacks = dict(base_hot_stacks)
        for stack_key, count in reshuffle_stacks.items():
            if stack_key in hot_stacks:
                hot_stacks[stack_key] += count
            else:
                hot_stacks[stack_key] = count

    return presim_decisions, hot_stacks, reshuffle_dest_stacks


def do_retrieval_sim(yard, target_id, above, block, dest_stacks=None):
    """Simulate a retrieval with reshuffles."""
    temp_containers = []
    for cid in reversed(above):
        info = yard.get_container_info(cid)
        removed_pos = yard.remove_container(cid)
        if removed_pos and info:
            temp_containers.append((cid, info))
    yard.remove_container(target_id)
    for cid, cont in reversed(temp_containers):
        reposition = find_reshuffle_pos(yard, block)
        if reposition:
            yard.place_container(cont, reposition)
            if dest_stacks is not None:
                key = (reposition.block, reposition.bay, reposition.row)
                dest_stacks[key] = dest_stacks.get(key, 0) + 1


def find_reshuffle_pos(yard, block):
    """Find position for reshuffled container."""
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


def compute_placement(yard_state, event, _seq, _placement_seq, hot_stacks, dest_stacks=None):
    """Compute placement with optional reshuffle-destination penalty."""
    cid = event.container_id
    eid = event.event_id
    if eid in _placement_seq:
        _seq[cid] = _placement_seq[eid]
    elif cid not in _seq:
        _seq[cid] = NEVER_RETRIEVED

    my_seq = _seq.get(cid, NEVER_RETRIEVED)

    best_pos = None
    best_key = (999, 999, 999, float("inf"), 999)

    for block_name, bi in yard_state.blocks.items():
        for bay in range(1, bi.bays + 1):
            for row in range(1, bi.rows + 1):
                h = yard_state.get_stack_height(block_name, bay, row)
                if h >= bi.tiers:
                    continue

                ri = 0
                top_seq = NEVER_RETRIEVED
                for tier in range(1, h + 1):
                    below_cid = yard_state.get_container_at(block_name, bay, row, tier)
                    if below_cid:
                        below_seq = _seq.get(below_cid, NEVER_RETRIEVED)
                        if below_seq < my_seq:
                            ri += 1
                        if tier == h:
                            top_seq = below_seq

                hot = hot_stacks.get((block_name, bay, row), 0)
                
                dest_penalty = 0
                if dest_stacks:
                    dest_penalty = dest_stacks.get((block_name, bay, row), 0)

                if h == 0:
                    seq_gap = 0.0
                elif top_seq >= my_seq:
                    seq_gap = top_seq - my_seq
                else:
                    seq_gap = float("inf")

                key = (ri, hot, dest_penalty, seq_gap, h)
                if key < best_key:
                    best_key = key
                    best_pos = Position(block_name, bay, row, h + 1)
                    if ri == 0 and hot == 0 and dest_penalty == 0 and h == 0:
                        return best_pos

    if best_pos is None:
        # greedy fallback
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


# --- Test variants ---
def run_variant(name, use_dest_penalty):
    _seq, _placement_seq = build_seqs(events_data, initial_state)
    hot_stacks = compute_hot_stacks(initial_state, _seq)
    
    presim_decisions, hot_stacks_updated, dest_stacks = presimulate(
        yard_layout, initial_state, events_data, _seq, _placement_seq, hot_stacks,
        track_dest=use_dest_penalty
    )
    
    # Restore initial-state seq
    for entry in initial_state.get("containers", []):
        cid = entry["container_id"]
        retrieval_queues = {}
        retrieval_seq_counter = 0
        for ev in events_data:
            if ev.get("type") in ("LOAD", "TRUCK_DLVR"):
                c = ev["container_id"]
                if c not in retrieval_queues:
                    retrieval_queues[c] = []
                retrieval_queues[c].append(retrieval_seq_counter)
                retrieval_seq_counter += 1
        seqs = retrieval_queues.get(cid, [])
        if seqs:
            _seq[cid] = seqs[0]
        else:
            _seq[cid] = NEVER_RETRIEVED
    
    if use_dest_penalty:
        print(f"  Reshuffle dest stacks found: {len(dest_stacks)}")
        print(f"  Total dest containers: {sum(dest_stacks.values())}")
    
    # Now run with the strategy
    class TestStrategy(PlacementStrategy):
        def initialize(self, yl, ist):
            pass
        def place_container(self, yard_state, event):
            eid = event.event_id
            if eid in presim_decisions:
                pos = presim_decisions[eid]
                if yard_state.is_position_valid(pos):
                    return pos
            return compute_placement(yard_state, event, _seq, _placement_seq,
                                    hot_stacks_updated, dest_stacks if use_dest_penalty else None)
        def on_container_retrieved(self, cid, pos, reshuffles):
            pass
        def on_event(self, event):
            pass
    
    os.environ["DATA_DIR"] = data_dir
    strategy = TestStrategy()
    sim = Simulator(yard_layout, initial_state, strategy)
    results = sim.run(events_data)
    score_info = compute_score(results)
    print(f"  {name}: reshuffles={score_info['total_reshuffles']}, R/R={score_info['reshuffle_ratio']:.4f}")
    return score_info['total_reshuffles']


print(f"Dataset: {data_dir}")
print()
print("Without dest penalty (baseline):")
r1 = run_variant("no_dest", False)
print()
print("With dest penalty:")
r2 = run_variant("with_dest", True)
print()
print(f"Difference: {r2 - r1} ({'+' if r2 > r1 else ''}{r2 - r1})")
