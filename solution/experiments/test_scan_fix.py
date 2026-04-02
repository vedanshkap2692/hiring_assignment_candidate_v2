#!/usr/bin/env python3
"""
Scan-order manipulation strategy:

1. Pre-simulate to identify cascade events (reshuffle destinations with RI>0)
2. For each cascade, identify the "bad" stack (early scan order, RI>0)
3. Before the cascade, place a high-seq container on the "bad" stack to make it taller
4. This causes the simulator to skip the bad stack and pick an RI=0 stack instead

The key: we sacrifice a slightly suboptimal placement (putting a high-seq container
on a stack where it creates RI>0) to prevent a cascade. If the container's seq is 
very high (retrieved late), the RI it creates may never materialize.
"""

import json
import os
import sys
import time
from collections import defaultdict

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


def compute_placement(yard_state, event, seq_map, placement_seq, hot_stacks):
    cid = event.container_id
    eid = event.event_id
    if eid in placement_seq:
        seq_map[cid] = placement_seq[eid]
    elif cid not in seq_map:
        seq_map[cid] = NEVER_RETRIEVED
    my_seq = seq_map.get(cid, NEVER_RETRIEVED)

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
                    below_cid = yard_state.get_container_at(block_name, bay, row, tier)
                    if below_cid:
                        below_seq = seq_map.get(below_cid, NEVER_RETRIEVED)
                        if below_seq < my_seq:
                            ri += 1
                        if tier == h:
                            top_seq = below_seq
                hot = hot_stacks.get((block_name, bay, row), 0)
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
    return best_pos or greedy_fallback(yard_state)


def presim_with_scan_fix(yard_layout, initial_state, parsed_events, seq_map,
                          placement_seq, hot_stacks_base, num_iterations=3):
    """Pre-sim that identifies cascade destinations and tries to prevent them
    by adding "bad stacks" to the hot_stacks map with very high weight.
    
    Additionally, in the final iteration, for each placement, if the container 
    has very high seq (NEVER_RETRIEVED or seq > 90th percentile) and there's a 
    "bad stack" in the same block at min height, place on that bad stack instead
    to make it taller and prevent the cascade.
    """
    
    seq_work = dict(seq_map)
    hot_stacks = dict(hot_stacks_base)
    presim_decisions = {}
    
    # Identify cascade-causing stacks from previous iterations
    bad_stacks_per_block = {}  # block -> set of (bay, row) that cause cascades
    
    for iteration in range(num_iterations):
        yard_sim = YardState(yard_layout)
        yard_sim.load_initial_state(initial_state)
        reshuffle_stacks = {}
        reshuffle_dest_stacks = {}
        cascade_bad_stacks = {}  # stacks that cause cascades
        
        for entry in initial_state.get("containers", []):
            cid = entry["container_id"]
            if cid in seq_map:
                seq_work[cid] = seq_map[cid]

        for event in parsed_events:
            if event.type in ("DISCHARGE", "TRUCK_RECV"):
                container = event.to_container()
                position = compute_placement(yard_sim, event, seq_work, placement_seq, hot_stacks)
                yard_sim.place_container(container, position)
                if iteration == num_iterations - 1:
                    presim_decisions[event.event_id] = position
                    
            elif event.type in ("LOAD", "TRUCK_DLVR"):
                pos = yard_sim.get_container_position(event.container_id)
                if pos is None:
                    continue
                above = yard_sim.get_containers_above(event.container_id)
                if above:
                    stack_key = (pos.block, pos.bay, pos.row)
                    reshuffle_stacks[stack_key] = reshuffle_stacks.get(stack_key, 0) + len(above)
                    
                    # Do retrieval and check for cascades
                    temp_containers = []
                    for cid in reversed(above):
                        info = yard_sim.get_container_info(cid)
                        removed_pos = yard_sim.remove_container(cid)
                        if removed_pos and info:
                            temp_containers.append((cid, info))
                    yard_sim.remove_container(event.container_id)
                    
                    for cid, cont in reversed(temp_containers):
                        reposition = find_reshuffle_pos(yard_sim, pos.block)
                        if reposition:
                            dest_key = (reposition.block, reposition.bay, reposition.row)
                            reshuffle_dest_stacks[dest_key] = reshuffle_dest_stacks.get(dest_key, 0) + 1
                            
                            # Check cascade
                            cid_seq = seq_work.get(cid, NEVER_RETRIEVED)
                            dest_h = yard_sim.get_stack_height(reposition.block, reposition.bay, reposition.row)
                            dest_ri = 0
                            for tier in range(1, dest_h + 1):
                                below_cid = yard_sim.get_container_at(reposition.block, reposition.bay, reposition.row, tier)
                                if below_cid:
                                    below_seq = seq_work.get(below_cid, NEVER_RETRIEVED)
                                    if below_seq < cid_seq:
                                        dest_ri += 1
                            
                            if dest_ri > 0:
                                # This stack causes cascade
                                cascade_bad_stacks[dest_key] = cascade_bad_stacks.get(dest_key, 0) + 1
                            
                            yard_sim.place_container(cont, reposition)
                else:
                    yard_sim.remove_container(event.container_id)

        # Merge
        hot_stacks = dict(hot_stacks_base)
        for sk, count in reshuffle_stacks.items():
            hot_stacks[sk] = hot_stacks.get(sk, 0) + count
        for sk, count in reshuffle_dest_stacks.items():
            hot_stacks[sk] = hot_stacks.get(sk, 0) + count
        # Add heavy penalty for cascade-causing stacks
        for sk, count in cascade_bad_stacks.items():
            hot_stacks[sk] = hot_stacks.get(sk, 0) + count * 5
        
        # Track bad stacks per block
        for sk in cascade_bad_stacks:
            block = sk[0]
            if block not in bad_stacks_per_block:
                bad_stacks_per_block[block] = set()
            bad_stacks_per_block[block].add((sk[1], sk[2]))

    return hot_stacks, presim_decisions, bad_stacks_per_block


def presim_with_scan_aware_placement(yard_layout, initial_state, parsed_events, seq_map,
                                      placement_seq, hot_stacks_base, num_iterations=4):
    """Enhanced pre-sim with scan-order-aware placement.
    
    After identifying bad stacks from early iterations, use a modified 
    placement that gives EXTRA hot weight to stacks that appear early in 
    scan order within their block (low bay*rows + row).
    """
    
    seq_work = dict(seq_map)
    hot_stacks = dict(hot_stacks_base)
    presim_decisions = {}
    
    for iteration in range(num_iterations):
        yard_sim = YardState(yard_layout)
        yard_sim.load_initial_state(initial_state)
        reshuffle_stacks = {}
        reshuffle_dest_stacks = {}
        cascade_bad_stacks = {}
        
        for entry in initial_state.get("containers", []):
            cid = entry["container_id"]
            if cid in seq_map:
                seq_work[cid] = seq_map[cid]

        for event in parsed_events:
            if event.type in ("DISCHARGE", "TRUCK_RECV"):
                container = event.to_container()
                position = compute_placement(yard_sim, event, seq_work, placement_seq, hot_stacks)
                yard_sim.place_container(container, position)
                if iteration == num_iterations - 1:
                    presim_decisions[event.event_id] = position
                    
            elif event.type in ("LOAD", "TRUCK_DLVR"):
                pos = yard_sim.get_container_position(event.container_id)
                if pos is None:
                    continue
                above = yard_sim.get_containers_above(event.container_id)
                if above:
                    stack_key = (pos.block, pos.bay, pos.row)
                    reshuffle_stacks[stack_key] = reshuffle_stacks.get(stack_key, 0) + len(above)
                    
                    temp_containers = []
                    for cid in reversed(above):
                        info = yard_sim.get_container_info(cid)
                        removed_pos = yard_sim.remove_container(cid)
                        if removed_pos and info:
                            temp_containers.append((cid, info))
                    yard_sim.remove_container(event.container_id)
                    
                    for cid, cont in reversed(temp_containers):
                        reposition = find_reshuffle_pos(yard_sim, pos.block)
                        if reposition:
                            dest_key = (reposition.block, reposition.bay, reposition.row)
                            reshuffle_dest_stacks[dest_key] = reshuffle_dest_stacks.get(dest_key, 0) + 1
                            
                            cid_seq = seq_work.get(cid, NEVER_RETRIEVED)
                            dest_h = yard_sim.get_stack_height(reposition.block, reposition.bay, reposition.row)
                            dest_ri = 0
                            for tier in range(1, dest_h + 1):
                                below_cid = yard_sim.get_container_at(reposition.block, reposition.bay, reposition.row, tier)
                                if below_cid:
                                    if seq_work.get(below_cid, NEVER_RETRIEVED) < cid_seq:
                                        dest_ri += 1
                            
                            if dest_ri > 0:
                                cascade_bad_stacks[dest_key] = cascade_bad_stacks.get(dest_key, 0) + 1
                            
                            yard_sim.place_container(cont, reposition)
                else:
                    yard_sim.remove_container(event.container_id)

        hot_stacks = dict(hot_stacks_base)
        for sk, count in reshuffle_stacks.items():
            hot_stacks[sk] = hot_stacks.get(sk, 0) + count
        for sk, count in reshuffle_dest_stacks.items():
            hot_stacks[sk] = hot_stacks.get(sk, 0) + count
        for sk, count in cascade_bad_stacks.items():
            hot_stacks[sk] = hot_stacks.get(sk, 0) + count * 3

    return hot_stacks, presim_decisions


def run_with_presim(yard_layout, initial_state, parsed_events, seq_map,
                    placement_seq, hot_stacks, presim_decisions):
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
            position = compute_placement(yard, event, seq_copy, placement_seq, hot_stacks)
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


def main():
    print(f"Loading data from {DATA_DIR}...")
    yard_layout, initial_state, events_data = load_data()
    _, placement_seq, seq_map = build_retrieval_data(events_data, initial_state)
    hot_stacks_base = compute_hot_stacks(initial_state, seq_map)
    parsed_events = parse_events(events_data)
    
    # Baseline
    print("\nBASELINE (3-iter presim):")
    t0 = time.time()
    seq_work = dict(seq_map)
    hot_stacks = dict(hot_stacks_base)
    presim_decisions = {}
    for iteration in range(3):
        yard_sim = YardState(yard_layout)
        yard_sim.load_initial_state(initial_state)
        rs = {}; rd = {}
        for entry in initial_state.get("containers", []):
            cid = entry["container_id"]
            if cid in seq_map: seq_work[cid] = seq_map[cid]
        for event in parsed_events:
            if event.type in ("DISCHARGE", "TRUCK_RECV"):
                container = event.to_container()
                pos = compute_placement(yard_sim, event, seq_work, placement_seq, hot_stacks)
                yard_sim.place_container(container, pos)
                if iteration == 2: presim_decisions[event.event_id] = pos
            elif event.type in ("LOAD", "TRUCK_DLVR"):
                pos = yard_sim.get_container_position(event.container_id)
                if not pos: continue
                above = yard_sim.get_containers_above(event.container_id)
                if above:
                    sk = (pos.block, pos.bay, pos.row)
                    rs[sk] = rs.get(sk, 0) + len(above)
                    do_retrieval_sim(yard_sim, event.container_id, above, pos.block, rd)
                else:
                    yard_sim.remove_container(event.container_id)
        hot_stacks = dict(hot_stacks_base)
        for sk, c in rs.items(): hot_stacks[sk] = hot_stacks.get(sk, 0) + c
        for sk, c in rd.items(): hot_stacks[sk] = hot_stacks.get(sk, 0) + c
    reshuffles, retrievals = run_with_presim(yard_layout, initial_state, parsed_events, seq_map, placement_seq, hot_stacks, presim_decisions)
    elapsed = time.time() - t0
    print(f"  Reshuffles: {reshuffles}, R/R: {reshuffles/retrievals:.4f}, Time: {elapsed:.1f}s")

    # Scan-fix: cascade penalty
    print("\nSCAN-FIX: 3-iter presim + cascade penalty (*5):")
    t0 = time.time()
    hot_sf, dec_sf, bad_stacks = presim_with_scan_fix(
        yard_layout, initial_state, parsed_events, dict(seq_map),
        placement_seq, hot_stacks_base, 3)
    reshuffles, retrievals = run_with_presim(
        yard_layout, initial_state, parsed_events, seq_map, placement_seq, hot_sf, dec_sf)
    elapsed = time.time() - t0
    print(f"  Reshuffles: {reshuffles}, R/R: {reshuffles/retrievals:.4f}, Time: {elapsed:.1f}s")
    print(f"  Bad stacks identified: {sum(len(v) for v in bad_stacks.values())}")
    
    # Scan-aware: 4-iter with cascade awareness
    print("\nSCAN-AWARE: 4-iter with cascade penalty (*3):")
    t0 = time.time()
    hot_sa, dec_sa = presim_with_scan_aware_placement(
        yard_layout, initial_state, parsed_events, dict(seq_map),
        placement_seq, hot_stacks_base, 4)
    reshuffles, retrievals = run_with_presim(
        yard_layout, initial_state, parsed_events, seq_map, placement_seq, hot_sa, dec_sa)
    elapsed = time.time() - t0
    print(f"  Reshuffles: {reshuffles}, R/R: {reshuffles/retrievals:.4f}, Time: {elapsed:.1f}s")
    
    # More iterations
    for n_iter in [5, 6]:
        print(f"\nSCAN-AWARE: {n_iter}-iter with cascade penalty (*3):")
        t0 = time.time()
        hot_n, dec_n = presim_with_scan_aware_placement(
            yard_layout, initial_state, parsed_events, dict(seq_map),
            placement_seq, hot_stacks_base, n_iter)
        reshuffles, retrievals = run_with_presim(
            yard_layout, initial_state, parsed_events, seq_map, placement_seq, hot_n, dec_n)
        elapsed = time.time() - t0
        print(f"  Reshuffles: {reshuffles}, R/R: {reshuffles/retrievals:.4f}, Time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
