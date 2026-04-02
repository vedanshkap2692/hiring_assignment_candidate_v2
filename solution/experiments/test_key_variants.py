#!/usr/bin/env python3
"""
Systematic key variant testing.

Test many different scoring keys to find the optimal combination.
Focus on finding orderings that reduce cascades specifically.
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models import Event, Position
from src.yard_state import YardState

NEVER_RETRIEVED = float("inf")
DATA_DIR = os.environ.get("DATA_DIR", "data/train")


def load_data():
    base = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base, "data", "yard_layout.json")) as f:
        yard_layout = json.load(f)
    with open(os.path.join(base, DATA_DIR, "initial_state.json")) as f:
        initial_state = json.load(f)
    with open(os.path.join(base, DATA_DIR, "events.jsonl")) as f:
        events_data = [json.loads(line) for line in f]
    return yard_layout, initial_state, events_data


def build_retrieval_data(events_data, initial_state):
    retrieval_queues = {}
    retrieval_seq = 0
    for ev in events_data:
        if ev.get("type") in ("LOAD", "TRUCK_DLVR"):
            cid = ev["container_id"]
            if cid not in retrieval_queues:
                retrieval_queues[cid] = []
            retrieval_queues[cid].append(retrieval_seq)
            retrieval_seq += 1

    placement_seq = {}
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
                placement_seq[ev["event_id"]] = seqs[n_consumed]
            else:
                placement_seq[ev["event_id"]] = NEVER_RETRIEVED

    seq_map = {}
    for entry in initial_state.get("containers", []):
        cid = entry["container_id"]
        seqs = retrieval_queues.get(cid, [])
        seq_map[cid] = seqs[0] if seqs else NEVER_RETRIEVED

    return retrieval_queues, placement_seq, seq_map


def compute_hot_stacks(initial_state, seq_map):
    pos_map = {}
    for entry in initial_state.get("containers", []):
        p = entry["position"]
        key = (p["block"], p["bay"], p["row"])
        if key not in pos_map:
            pos_map[key] = []
        pos_map[key].append((p["tier"], entry["container_id"]))

    hot_stacks = {}
    for stack_key, tier_cids in pos_map.items():
        tier_cids.sort()
        if len(tier_cids) <= 1:
            continue
        seqs = [seq_map.get(cid, NEVER_RETRIEVED) for _, cid in tier_cids]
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


def find_reshuffle_pos(yard, block):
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
    return best_pos


def do_retrieval_sim(yard, target_id, above, block, dest_stacks=None):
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
                dest_key = (reposition.block, reposition.bay, reposition.row)
                dest_stacks[dest_key] = dest_stacks.get(dest_key, 0) + 1


def parse_events(events_data):
    parsed = []
    for ev in events_data:
        parsed.append(Event(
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
    return parsed


def greedy_fallback(yard_state):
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


def make_placement_fn(key_fn_maker):
    """Create a placement function from a key-maker."""
    def placement_fn(yard_state, event, seq_map, placement_seq, hot_stacks):
        cid = event.container_id
        eid = event.event_id
        if eid in placement_seq:
            seq_map[cid] = placement_seq[eid]
        elif cid not in seq_map:
            seq_map[cid] = NEVER_RETRIEVED
        my_seq = seq_map.get(cid, NEVER_RETRIEVED)

        best_pos = None
        best_key = None

        for block_name, bi in yard_state.blocks.items():
            for bay in range(1, bi.bays + 1):
                for row in range(1, bi.rows + 1):
                    h = yard_state.get_stack_height(block_name, bay, row)
                    if h >= bi.tiers:
                        continue

                    ri = 0
                    top_seq = NEVER_RETRIEVED
                    min_seq_below = NEVER_RETRIEVED
                    for tier in range(1, h + 1):
                        below_cid = yard_state.get_container_at(block_name, bay, row, tier)
                        if below_cid:
                            below_seq = seq_map.get(below_cid, NEVER_RETRIEVED)
                            if below_seq < my_seq:
                                ri += 1
                            if tier == h:
                                top_seq = below_seq
                            if below_seq < min_seq_below:
                                min_seq_below = below_seq

                    hot = hot_stacks.get((block_name, bay, row), 0)

                    if h == 0:
                        seq_gap = 0.0
                    elif top_seq >= my_seq:
                        seq_gap = top_seq - my_seq
                    else:
                        seq_gap = float("inf")

                    # Support gap: how much support the stack provides 
                    # (min_seq_below - my_seq, higher = more support)
                    if h == 0:
                        support_gap = 0.0
                    else:
                        support_gap = min_seq_below - my_seq if min_seq_below >= my_seq else -1.0

                    # Capacity left
                    capacity_left = bi.tiers - h

                    key = key_fn_maker(ri, hot, seq_gap, h, support_gap, capacity_left, bi)
                    if best_key is None or key < best_key:
                        best_key = key
                        best_pos = Position(block_name, bay, row, h + 1)

        return best_pos or greedy_fallback(yard_state)
    return placement_fn


def run_presim(yard_layout, initial_state, parsed_events, seq_map, 
               placement_seq, hot_stacks_base, placement_fn, num_iterations=3):
    seq_work = dict(seq_map)
    hot_stacks = dict(hot_stacks_base)
    presim_decisions = {}

    for iteration in range(num_iterations):
        yard_sim = YardState(yard_layout)
        yard_sim.load_initial_state(initial_state)
        reshuffle_stacks = {}
        reshuffle_dest_stacks = {}

        for entry in initial_state.get("containers", []):
            cid = entry["container_id"]
            if cid in seq_map:
                seq_work[cid] = seq_map[cid]

        for event in parsed_events:
            if event.type in ("DISCHARGE", "TRUCK_RECV"):
                container = event.to_container()
                position = placement_fn(yard_sim, event, seq_work, placement_seq, hot_stacks)
                yard_sim.place_container(container, position)
                if iteration == num_iterations - 1:
                    presim_decisions[event.event_id] = position
            elif event.type in ("LOAD", "TRUCK_DLVR"):
                pos = yard_sim.get_container_position(event.container_id)
                if pos is None:
                    continue
                above = yard_sim.get_containers_above(event.container_id)
                if above:
                    sk = (pos.block, pos.bay, pos.row)
                    reshuffle_stacks[sk] = reshuffle_stacks.get(sk, 0) + len(above)
                    do_retrieval_sim(yard_sim, event.container_id, above, pos.block, reshuffle_dest_stacks)
                else:
                    yard_sim.remove_container(event.container_id)

        hot_stacks = dict(hot_stacks_base)
        for sk, c in reshuffle_stacks.items():
            hot_stacks[sk] = hot_stacks.get(sk, 0) + c
        for sk, c in reshuffle_dest_stacks.items():
            hot_stacks[sk] = hot_stacks.get(sk, 0) + c

    return hot_stacks, presim_decisions


def run_final(yard_layout, initial_state, parsed_events, seq_map,
              placement_seq, hot_stacks, presim_decisions, placement_fn):
    seq_copy = dict(seq_map)
    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)
    total_reshuffles = 0
    total_retrievals = 0

    for event in parsed_events:
        if event.type in ("DISCHARGE", "TRUCK_RECV"):
            container = event.to_container()
            eid = event.event_id
            if eid in presim_decisions:
                pos = presim_decisions[eid]
                if yard.is_position_valid(pos):
                    yard.place_container(container, pos)
                    cid = event.container_id
                    if eid in placement_seq:
                        seq_copy[cid] = placement_seq[eid]
                    elif cid not in seq_copy:
                        seq_copy[cid] = NEVER_RETRIEVED
                    continue
            position = placement_fn(yard, event, seq_copy, placement_seq, hot_stacks)
            if position:
                yard.place_container(container, position)
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            total_retrievals += 1
            pos = yard.get_container_position(event.container_id)
            if pos is None:
                continue
            above = yard.get_containers_above(event.container_id)
            total_reshuffles += len(above)
            if above:
                do_retrieval_sim(yard, event.container_id, above, pos.block)
            else:
                yard.remove_container(event.container_id)

    return total_reshuffles, total_retrievals


def test_variant(name, key_fn_maker, yard_layout, initial_state, parsed_events,
                 seq_map, placement_seq, hot_stacks_base):
    fn = make_placement_fn(key_fn_maker)
    t0 = time.time()
    hot, dec = run_presim(yard_layout, initial_state, parsed_events, dict(seq_map),
                          placement_seq, hot_stacks_base, fn, 3)
    rs, rt = run_final(yard_layout, initial_state, parsed_events, seq_map,
                       placement_seq, hot, dec, fn)
    elapsed = time.time() - t0
    rr = rs / rt
    print(f"  {name:45s} => {rs:5d} R, R/R={rr:.4f}, {elapsed:.1f}s")
    return rs


def main():
    print(f"Loading data from {DATA_DIR}...")
    yard_layout, initial_state, events_data = load_data()
    _, placement_seq, seq_map = build_retrieval_data(events_data, initial_state)
    hot_stacks_base = compute_hot_stacks(initial_state, seq_map)
    parsed_events = parse_events(events_data)

    variants = [
        # Baseline
        ("baseline (ri,hot,sg,h)",
         lambda ri, hot, sg, h, sup, cap, bi: (ri, hot, sg, h)),

        # Height before seq_gap
        ("(ri,hot,h,sg)",
         lambda ri, hot, sg, h, sup, cap, bi: (ri, hot, h, sg)),

        # Support gap instead of seq_gap
        ("(ri,hot,sup,h)",
         lambda ri, hot, sg, h, sup, cap, bi: (ri, hot, -sup if sup >= 0 else float("inf"), h)),

        # Prefer fuller stacks (higher h) to consolidate
        ("(ri,hot,sg,-h) stack",
         lambda ri, hot, sg, h, sup, cap, bi: (ri, hot, sg, -h)),

        # Prefer fuller when ri=0, short otherwise
        ("(ri,hot,sg, h if ri>0 else -h)",
         lambda ri, hot, sg, h, sup, cap, bi: (ri, hot, sg, h if ri > 0 else -h)),

        # Binary hot (1 vs 0) instead of count
        ("(ri, bin_hot, sg, h)",
         lambda ri, hot, sg, h, sup, cap, bi: (ri, min(hot, 1), sg, h)),

        # Hot with threshold
        ("(ri, hot>3, sg, h)",
         lambda ri, hot, sg, h, sup, cap, bi: (ri, 1 if hot > 3 else 0, sg, h)),

        # Hot capped at 2
        ("(ri, min(hot,2), sg, h)",
         lambda ri, hot, sg, h, sup, cap, bi: (ri, min(hot, 2), sg, h)),

        # Capacity preservation
        ("(ri, hot, sg, cap_left)",
         lambda ri, hot, sg, h, sup, cap, bi: (ri, hot, sg, -cap)),

        # RI as binary
        ("(bin_ri, hot, sg, h)",
         lambda ri, hot, sg, h, sup, cap, bi: (min(ri, 1), hot, sg, h)),

        # Height-normalized hot
        ("(ri, hot/max(h,1), sg, h)",
         lambda ri, hot, sg, h, sup, cap, bi: (ri, hot / max(h, 1), sg, h)),

        # Prefer capacity > 2
        ("(ri, hot, sg, 0 if cap>2 else 1, h)",
         lambda ri, hot, sg, h, sup, cap, bi: (ri, hot, sg, 0 if cap > 2 else 1, h)),

        # Seq_gap bucketed
        ("(ri, hot, sg_bucket, h)",
         lambda ri, hot, sg, h, sup, cap, bi: (ri, hot, 0 if sg == 0 else (1 if sg < 100 else (2 if sg < 1000 else 3)), h)),

        # Combine support and seq_gap
        ("(ri, hot, sg, sup<0, h)",
         lambda ri, hot, sg, h, sup, cap, bi: (ri, hot, sg, 1 if sup < 0 else 0, h)),

        # Height percentage
        ("(ri, hot, sg, h/tiers)",
         lambda ri, hot, sg, h, sup, cap, bi: (ri, hot, sg, h / bi.tiers)),
    ]

    print(f"\nTesting {len(variants)} variants on {DATA_DIR}:")
    results = []
    for name, key_fn in variants:
        rs = test_variant(name, key_fn, yard_layout, initial_state, parsed_events,
                         seq_map, placement_seq, hot_stacks_base)
        results.append((name, rs))
    
    print("\n=== SORTED RESULTS ===")
    results.sort(key=lambda x: x[1])
    for name, rs in results:
        print(f"  {rs:5d} - {name}")


if __name__ == "__main__":
    main()
